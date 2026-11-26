"""Train and evaluate the histogram Flow Matching side experiment on cached data."""

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from scripts.data.dials import load_dataset
from scripts.data.grouping import group_lumisections
from scripts.models.config import CAMPAIGNS, DIALS, IDS, LS_MODES, OUT, SEED, GMM_DEVIANCE
from scripts.models.core import THRESHOLD_QUANTILE
from scripts.models.flow_histograms import prepare
from scripts.models.model_05_flow_matching import (
    NAME, SETTINGS, build_model, flow_matching_loss, negative_log_likelihood)
from scripts.models.preprocessing import training_context
from scripts.plotting.scores import plot_stage, quality_labels
from scripts.predict import evaluation


def fit(values, conditions, frame, settings):
    """Train with fresh noise; use the same full Validation noise each epoch."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build_model(values.shape[1], conditions.shape[1], settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    inputs, context = torch.from_numpy(values), torch.from_numpy(conditions)
    train = np.flatnonzero(frame.split.eq('train'))
    validation = np.flatnonzero(frame.split.eq('validation'))
    history = dict(train=[], validation=[], best_epoch=0,
                   loss='Flow Matching velocity MSE', training_years=[2024, 2025, 2026],
                   stop_reason='max_epochs', min_relative_improvement=1e-4)
    best, stopping_best, state, stale = np.inf, np.inf, None, 0
    started = perf_counter()
    for epoch in range(1, settings['epochs']+1):
        model.train()
        total = 0.
        shuffled = rng.permutation(train)
        for first in range(0, len(shuffled), settings['batch_size']):
            rows = shuffled[first:first+settings['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            loss = flow_matching_loss(model, inputs[rows], context[rows])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite Flow Matching training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(rows)
        model.eval()
        checked = 0.
        generator = torch.Generator().manual_seed(SEED+1)
        with torch.no_grad():
            for first in range(0, len(validation), settings['batch_size']):
                rows = validation[first:first+settings['batch_size']]
                loss = flow_matching_loss(model, inputs[rows], context[rows], generator=generator)
                checked += float(loss)*len(rows)
        checked /= len(validation)
        if not np.isfinite(checked):
            raise FloatingPointError('Nonfinite Flow Matching Validation loss')
        history['train'].append(total/len(train))
        history['validation'].append(checked)
        print(f'Epoch {epoch:03d}: train={history["train"][-1]:.7g}, '
              f'validation={checked:.7g}, elapsed={perf_counter()-started:.1f}s', flush=True)
        if checked < best:
            best, state = checked, copy.deepcopy(model.state_dict())
            history['best_epoch'] = epoch
        if checked < stopping_best*(1-history['min_relative_improvement']):
            stopping_best, stale = checked, 0
        else:
            stale += 1
            if stale >= settings['patience']:
                history['stop_reason'] = 'early_stopping'
                break
    model.load_state_dict(state)
    history['seconds'] = perf_counter()-started
    history['completed_epochs'] = len(history['train'])
    history['best_validation_loss'] = best
    print(f'Training stopped: {history["stop_reason"]}; '
          f'completed={history["completed_epochs"]}, best={history["best_epoch"]}', flush=True)
    return model.eval(), history


def solver_check(model, values, conditions, frame, settings):
    """Choose numerical accuracy using fixed Good Validation observations only."""
    rng = np.random.default_rng(SEED)
    observed = frame.loc[frame.split.eq('validation')]
    members = list(rng.choice(observed.index, min(128, len(observed)), replace=False))
    for ascending in (True, False):
        members.extend(observed.sort_values('eta_entries', ascending=ascending).head(16).index)
        order = np.argsort(conditions[observed.index, -1], kind='stable')
        members.extend(observed.index[order[:16] if ascending else order[-16:]])
    rows = np.unique(members)
    arguments = dict(method=settings['likelihood_method'],
                     batch_size=settings['likelihood_batch_size'])
    steps, records = settings['likelihood_steps'], []
    coarse = negative_log_likelihood(model, values[rows], conditions[rows], steps=steps, **arguments)
    for _ in range(3):
        fine = negative_log_likelihood(model, values[rows], conditions[rows], steps=steps*2, **arguments)
        difference = np.abs(coarse-fine)
        spread = max(1., float(np.quantile(np.abs(fine-fine.mean()), .99)))
        rank = float(spearmanr(coarse, fine).statistic)
        record = dict(steps=steps, reference_steps=steps*2, observations=len(rows),
            median_absolute_nll_error=float(np.median(difference)),
            p99_absolute_nll_error=float(np.quantile(difference, .99)),
            p99_error_over_typicality_scale=float(np.quantile(difference, .99)/spread),
            spearman=rank)
        records.append(record)
        print('ODE convergence:', json.dumps(record), flush=True)
        if record['p99_error_over_typicality_scale'] <= .005 and rank >= .999:
            return steps, records
        coarse, steps = fine, steps*2
    raise FloatingPointError('ODE likelihood has not converged; inspect the saved model before scoring')


def compare_gmm(scores, threshold, mode, campaign):
    """Use identical independent held-out intervals if matching GMM results exist."""
    source = OUT/'predict'/campaign/mode/GMM_DEVIANCE
    if not all((source/name).is_file() for name in ('scores.parquet', 'metrics.json')):
        return dict(status='pending', reason='Matching GMM predictions are not available yet')
    baseline = pd.read_parquet(source/'scores.parquet')
    metadata = json.loads((source/'metrics.json').read_text())
    if metadata.get('campaign') != campaign or metadata.get('experiment') != GMM_DEVIANCE:
        raise ValueError('GMM comparison metadata belongs to a different experiment/campaign')
    key = IDS+(['ls_end', 'n_ls'] if 'n_ls' in scores else [])
    current = scores.loc[scores.split.eq('test') & scores.common_test]
    other = baseline.loc[baseline.split.eq('test') & baseline.common_test]
    joined = current.merge(other[key+['flagged']], on=key, validate='one_to_one',
                           how='outer', indicator=True, suffixes=('', '_gmm'))
    if not joined._merge.eq('both').all():
        raise ValueError('GMM and Flow Matching do not share identical blind Test intervals')
    records = []
    for label in quality_labels(current).unique():
        selected = joined.loc[quality_labels(joined).eq(label)]
        records.append(dict(quality=label, observations=len(selected),
            flow_flag_fraction=float(selected.flagged.mean()),
            gmm_flag_fraction=float(selected.flagged_gmm.mean())))
    return dict(status='complete', cohort='identical common-Test observations',
                flow_threshold=threshold, gmm_threshold=metadata['threshold'], records=records)


def quality_summary(scores):
    """Keep reconstruction verdicts distinct from DCS mask membership."""
    test = scores.loc[scores.split.eq('test')].copy()
    test['quality'] = quality_labels(test)
    result = {}
    for cohort, mask in (('common_test', test.common_test),
                         ('same_run_test', test.test_group.eq('same_run_test')),
                         ('all_test', np.ones(len(test), dtype=bool))):
        selected = test.loc[mask]
        categories = []
        for quality, rows in selected.groupby('quality'):
            weight = rows.n_ls if 'n_ls' in rows else np.ones(len(rows))
            flagged = rows.flagged.to_numpy(bool)
            original_ls, flagged_ls = int(np.sum(weight)), int(np.sum(weight[flagged]))
            categories.append(dict(quality=quality, observations=len(rows),
                flagged=int(flagged.sum()), flag_fraction=float(flagged.mean()),
                original_ls=original_ls, flagged_ls=flagged_ls,
                ls_flag_fraction=flagged_ls/original_ls))
        labeled = selected.loc[selected.quality.isin(('Good', 'RR-muon Bad'))]
        auc = (float(roc_auc_score(labeled.quality.eq('RR-muon Bad'), labeled.anomaly_score))
               if labeled.quality.nunique() == 2 else None)
        result[cohort] = dict(categories=categories, auroc_rr_bad_vs_good=auc)
    good = test.loc[test.common_test & test.quality.eq('Good')]
    conditions = []
    for field, edges in (('pileup', [0, 10, 20, 40, 60, np.inf]),
                         ('eta_entries', [0, 100, 1000, 5000, 10000, np.inf])):
        bins = pd.cut(good[field], edges, right=False)
        for label, rows in good.groupby(bins, observed=True):
            conditions.append(dict(field=field, interval=str(label), observations=len(rows),
                                   flag_fraction=float(rows.flagged.mean())))
    result['common_good_conditions'] = conditions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', choices=CAMPAIGNS, default='02_json_dcs_rr_muon')
    parser.add_argument('--ls-mode', choices=LS_MODES, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    relative = Path(args.campaign)/args.ls_mode/NAME
    model_folder, prediction_folder, plot_folder = [OUT/category/relative
        for category in ('model', 'predict', 'plots')]
    for folder in (model_folder, prediction_folder, plot_folder):
        folder.mkdir(parents=True, exist_ok=True)
    model_path = model_folder/'model.pt'
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False) if model_path.exists() else None
    dataset = load_dataset(DIALS, split=True, years=[2024, 2025, 2026],
                           quality_split=True, campaign=args.campaign)
    if args.ls_mode == 'ls_group_1pb':
        dataset = group_lumisections(dataset, min_recorded_lumi=1.)
    selection = training_context(dataset)
    frame = dataset['frame'].copy()
    if checkpoint is not None and (checkpoint['signature'] != selection['signature']
                                   or checkpoint['settings'] != SETTINGS):
        raise ValueError('Saved flow uses different data/settings; preserve its directory before rerunning')
    values, conditions, transform, diagnostics = prepare(dataset,
        checkpoint['transform'] if checkpoint else None, seed=SEED)
    run_split = dataset['run_split']
    del dataset
    gc.collect()
    print(f'{args.ls_mode}: {len(frame):,} observations, {values.shape[1]} bins, '
          f'{conditions.shape[1]} conditions; CPU with exact divergence', flush=True)
    if checkpoint is None:
        model, history = fit(values, conditions, frame, SETTINGS)
        checkpoint = dict(experiment=NAME, campaign=args.campaign, ls_mode=args.ls_mode,
            settings=dict(SETTINGS), signature=selection['signature'], run_split=run_split,
            state_dict=model.state_dict(), input_dim=values.shape[1], context_dim=conditions.shape[1],
            transform=transform, history=history, seed=SEED)
        torch.save(checkpoint, model_path)
    else:
        model = build_model(checkpoint['input_dim'], checkpoint['context_dim'], checkpoint['settings'])
        model.load_state_dict(checkpoint['state_dict'])
        history = checkpoint['history']
        print('Reusing frozen Flow Matching weights', flush=True)
    steps, convergence = solver_check(model, values, conditions, frame, SETTINGS)
    rows = np.flatnonzero(frame.split.isin(('validation', 'test')))
    raw_nll = np.full(len(frame), np.nan)
    started = perf_counter()
    for first in range(0, len(rows), 8192):
        batch = rows[first:first+8192]
        raw_nll[batch] = negative_log_likelihood(model, values[batch], conditions[batch],
            steps=steps, method=SETTINGS['likelihood_method'],
            batch_size=SETTINGS['likelihood_batch_size'])
        print(f'Density {min(first+8192, len(rows)):,}/{len(rows):,}; '
              f'{perf_counter()-started:.1f}s', flush=True)
    validation = frame.split.eq('validation').to_numpy()
    center = float(raw_nll[validation].mean())
    anomaly = np.abs(raw_nll-center)
    threshold = float(np.quantile(anomaly[validation], THRESHOLD_QUANTILE))
    if not np.isfinite(threshold) or threshold <= 0:
        raise FloatingPointError('Expected a positive Good-Validation typicality threshold')
    scores = frame.assign(raw_nll=raw_nll, signed_delta_nll=raw_nll-center,
        continuous_count_nll=raw_nll-diagnostics['log_abs_det'],
        anomaly_score=anomaly, pileup=diagnostics['pileup'])
    scores['flagged'] = pd.array(np.where(np.isfinite(anomaly), anomaly > threshold, None), dtype='boolean')
    for me, counts in enumerate(diagnostics['native_count'].T):
        scores[f'native_count_{me}'] = counts
    checkpoint.update(threshold=threshold, quantile=THRESHOLD_QUANTILE,
                      nll_center=center, likelihood_steps=steps,
                      score_definition='abs(transformed_histogram_NLL - mean_Good_Validation_NLL)')
    torch.save(checkpoint, model_path)
    metrics = dict(experiment=NAME, campaign=args.campaign, ls_mode=args.ls_mode,
        checkpoint=os.path.relpath(model_path, prediction_folder),
        checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        signature=checkpoint['signature'], split_policy=selection['signature']['split_policy'],
        quantile=THRESHOLD_QUANTILE, threshold=threshold, nll_center=center,
        score_definition=checkpoint['score_definition'], density_space=transform['density_space'],
        density_seconds=perf_counter()-started, numerical_checks=convergence,
        validation_observations=int(validation.sum()), evaluation=evaluation(scores),
        quality_evaluation=quality_summary(scores),
        gmm_comparison=compare_gmm(scores, threshold, args.ls_mode, args.campaign))
    scores.to_parquet(prediction_folder/'scores.parquet', index=False)
    (prediction_folder/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    if args.ls_mode == 'ls_group_1pb':
        history = dict(history, cohort_label='Grouped LS')
    plot_stage(scores, history, threshold, plot_folder)
    print(f'Completed {relative}; threshold={threshold:.7g}', flush=True)


if __name__ == '__main__':
    main()
