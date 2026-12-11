"""Train one AE on RR Muon/DCS Good LS and calibrate its fixed threshold."""

import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from src.dataset.build import load_dataset_for_mode
from src.config import (CAMPAIGNS, DATASET_OUT, DEFAULT_CAMPAIGN, DEFAULT_LS_MODE, DIALS,
                        EXPERIMENTS, GMM_AE, LS_MODES, PREFIT_OUT, SEED, SPLIT_POLICY,
                        TRAIN_OUT, output_scope)
from src.models.core import THRESHOLD_QUANTILE, calibrate, load_checkpoint, model_spec
from src.models.preprocessing import model_features, standardized_inputs, training_context


def feature_loss(predicted, observed, mask, feature_me, n_mes):
    """Average observed feature residuals within each ME, then across MEs."""
    indices = feature_me[None, :].expand(len(observed), -1)
    sums = observed.new_zeros((len(observed), n_mes)).scatter_add_(
        1, indices, torch.where(mask, (predicted - observed).square(), 0))
    counts = observed.new_zeros((len(observed), n_mes)).scatter_add_(1, indices, mask.to(observed.dtype))
    valid = counts > 0
    per_me = sums / counts.clamp_min(1)
    per_ls = torch.where(valid, per_me, 0).sum(1) / valid.sum(1).clamp_min(1)
    return per_ls[valid.any(1)].mean()


def fit_network(inputs, masks, owners, train, monitor, spec, *, scaler=None,
                basis=None, histograms=None):
    settings = spec.SETTINGS
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = spec.build_model(inputs.shape[1], settings)
    free = settings.get('free', False)
    device = torch.device(settings.get('training_device', 'cpu') if free else 'cpu')
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['lr'],
                                 weight_decay=settings['weight_decay'])
    batch_size = settings['batch_size']
    feature_me = torch.as_tensor(owners, dtype=torch.long)
    n_mes = int(feature_me.max()) + 1
    if basis is not None:
        mean, scale = torch.from_numpy(scaler.mean_), torch.from_numpy(scaler.scale_)
        if not free:
            raise ValueError('Gaussian AEs require free parameters')
        mean, scale = mean.to(device=device, dtype=torch.float32), scale.to(device=device, dtype=torch.float32)

    # Keep zero-copy CPU count tensors; only Train/monitoring batches enter loss.
    if free:
        from src.prefit.free_gaussian import parameter_slices

        blocks = parameter_slices(basis)
        starts = [block.start for block in blocks]
        if histograms is None or len(histograms) != n_mes:
            raise ValueError('Count deviance needs the native input histograms')
        native_counts = [torch.from_numpy(np.asarray(counts)) for counts in histograms]

    def free_objective(rows, monitoring):
        from src.prefit.free_gaussian import probabilities_torch
        from src.prefit.histogram_statistics import deviance

        values = inputs[rows].to(device)
        observed = masks[rows][:, starts].to(device)

        def residual(predicted, me, selected):
            columns = blocks[me]
            raw = predicted[:, columns]*scale[columns] + mean[columns]
            actual = native_counts[me][rows[selected.cpu().numpy()]].to(device=device, dtype=torch.float32)
            decoded = probabilities_torch(raw, basis[me])
            return deviance(actual, decoded)

        if monitoring:
            errors = values.new_zeros((len(rows), n_mes))
            for me in range(n_mes):
                selected = observed[:, me]
                if selected.any():
                    predicted = model(values[selected], observed[selected], me)
                    errors[selected, me] = residual(predicted, me, selected)
            return (errors.sum(1) / observed.sum(1).clamp_min(1)).mean()
        target_me = torch.rand(observed.shape, device=device).masked_fill(~observed, -1).argmax(1)
        predicted = model(values, observed, target_me)
        errors = values.new_zeros(len(rows))
        for me in range(n_mes):
            selected = target_me == me
            if selected.any():
                errors[selected] = residual(predicted[selected], me, selected)
        return errors.mean()

    def objective(rows, *, monitoring=False):
        if free:
            return free_objective(rows, monitoring)
        predicted = model(inputs[rows])
        return feature_loss(predicted, inputs[rows], masks[rows], feature_me, n_mes)

    history = dict(train=[], validation=[], best_epoch=0,
                   loss='Hidden-ME Input–Predict count deviance' if basis is not None else 'ME-balanced feature MSE')
    best, state, stale = float('inf'), None, 0
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        total = 0.
        shuffled = rng.permutation(train)
        for first in range(0, len(shuffled), batch_size):
            rows = shuffled[first:first + batch_size]
            optimizer.zero_grad(set_to_none=True)
            value = objective(rows)
            if not torch.isfinite(value):
                raise FloatingPointError('Nonfinite training loss')
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(value.detach()) * len(rows)
        model.eval()
        checked = 0.
        with torch.no_grad():
            for first in range(0, len(monitor), batch_size):
                rows = monitor[first:first + batch_size]
                checked += float(objective(rows, monitoring=True)) * len(rows)
        checked /= len(monitor)
        if not np.isfinite(checked):
            raise FloatingPointError('Nonfinite monitoring loss')
        history['train'].append(total / len(train))
        history['validation'].append(checked)
        print(f'{spec.NAME} epoch {epoch:03d}: train {total/len(train):.7g}, monitor {checked:.7g}', flush=True)
        if checked < best * (1 - 1e-4):
            best, state, stale = checked, copy.deepcopy(model.state_dict()), 0
            history['best_epoch'] = epoch
        else:
            stale += 1
            if stale >= settings['patience']:
                break
    model.load_state_dict(state)
    return dict(state_dict={key: value.detach().cpu() for key, value in state.items()},
                history=history, training_device=str(device))


def fit(dataset, context, spec, *, basis=None):
    settings = dict(spec.SETTINGS)
    saved = dict(settings=settings, signature=context['signature'], experiment=spec.NAME,
                 me_names=dataset['me_names'], axes=dataset['axes'], run_split=dataset['run_split'],
                 excluded_zero_eta_ls=dataset['excluded_zero_eta_ls'],
                 excluded_seen_run_ls=dataset.get('excluded_seen_run_ls', 0))
    saved.update(ls_grouping=dataset.get('ls_grouping'),
                 grouping_summary=dataset.get('grouping_summary'))
    if dataset.get('campaign'):
        saved.update(campaign=dataset['campaign'], complexity_selection=dataset['complexity_selection'])
    if spec.KIND == 'gmm':
        from src.prefit.shared_gaussian import basis_fingerprint, fit_basis

        saved['basis'] = basis if basis is not None else fit_basis(
            dataset['histograms'], dataset['axes'], context['train'],
            components=settings['components'], iterations=settings['basis_iterations'],
            reference_iterations=settings['reference_iterations'],
            scale_floor_bins=settings['scale_floor_bins'])
        saved['basis_sha256'] = basis_fingerprint(saved['basis'])
    features, mask, owners, names = model_features(dataset, spec, settings, basis=saved.get('basis'))
    features, mask = np.asarray(features, dtype=np.float32), np.asarray(mask, dtype=bool)
    if features.shape != mask.shape or not np.isfinite(features[mask]).all():
        raise ValueError('Expected finite aligned observed features')
    available = mask.any(1)
    train = np.flatnonzero(context['train'] & available)
    monitor = context['monitor_indices']
    monitor = monitor[available[monitor]]
    if not len(train) or not len(monitor) or np.intersect1d(train, monitor).size:
        raise ValueError('Expected nonempty disjoint Train and monitoring LS')
    if (mask[train].sum(0) == 0).any():
        raise ValueError('A feature has no observed Good training values')
    scaler = StandardScaler().fit(np.where(mask[train], features[train], np.nan))
    inputs = torch.from_numpy(standardized_inputs(features, mask, scaler))
    saved.update(scaler=scaler, features=list(names), feature_me=owners,
                 input_dim=inputs.shape[1], training_ls=len(train), monitoring_ls=len(monitor),
                 prefit_cache=dataset.get('prefit_cache', {}))
    if settings.get('masked'):
        saved['masking'] = dict(unit='whole ME', training='one random observed target per LS',
                               inference='one pass per target ME', availability_bits=len(dataset['me_names']))
    saved.update(fit_network(inputs, torch.from_numpy(mask), owners, train, monitor, spec,
                             scaler=scaler, basis=saved.get('basis'),
                             histograms=dataset['histograms']))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=[f'model_{name}' for name in EXPERIMENTS])
    parser.add_argument('--data', type=Path, default=DIALS)
    parser.add_argument('--years', type=int, nargs='+')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ls-mode', choices=LS_MODES, default=DEFAULT_LS_MODE)
    parser.add_argument('--campaign', choices=CAMPAIGNS, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    spec = model_spec(args.model)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = load_dataset_for_mode(args.ls_mode, root=args.data,
                                    years=args.years, campaign=args.campaign)
    manifest_path = PREFIT_OUT/'complexity'/'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f'Run bash scripts/models/prefit.sh (or python -m src.prefit.complexity --campaign {args.campaign}) first')
    manifest = json.loads(manifest_path.read_text())
    from src.prefit.complexity import CANDIDATES, PU_SAMPLING_POLICY, SELECTION_RULE

    if (not manifest.get('completed') or manifest['campaign'] != args.campaign
            or manifest['candidates'] != list(CANDIDATES)
            or manifest['selection_rule'] != SELECTION_RULE
            or manifest['me_names'] != dataset['me_names']
            or manifest['complexity_fit_runs'] != dataset['run_split']['complexity_fit']
            or manifest['complexity_evaluate_runs'] != dataset['run_split']['complexity_evaluate']
            or manifest['selection_source_sha256'] != dataset['selection_source_sha256']):
        raise ValueError('Complexity selection uses different fitting/evaluation runs or source data')
    if (dataset.get('split_policy') == SPLIT_POLICY
            and manifest.get('sampling_policy') != PU_SAMPLING_POLICY):
        raise ValueError('PU coverage requires Gaussian-selection samples covering each populated PU bin')
    dataset['complexity_selection'] = manifest
    if spec.KIND == 'gmm':
        spec = SimpleNamespace(NAME=spec.NAME, KIND=spec.KIND, build_model=spec.build_model,
                               SETTINGS=dict(spec.SETTINGS, components=manifest['components']))
    relative = output_scope(args.ls_mode, campaign=args.campaign) / spec.NAME
    folder = args.output or TRAIN_OUT/relative
    path = folder/'model.pt'
    context = training_context(dataset)
    split_folder = DATASET_OUT/relative.parent
    split_folder.mkdir(parents=True, exist_ok=True)
    frame = dataset['frame']
    if not (split_folder/'ls_splits.parquet').is_file():
        temporary = split_folder/f'ls_splits.{os.getpid()}.tmp'
        frame.to_parquet(temporary, index=False)
        temporary.replace(split_folder/'ls_splits.parquet')
        temporary = split_folder/f'split_counts.{os.getpid()}.tmp'
        frame.assign(original_ls=frame['n_ls'] if 'n_ls' in frame else 1).groupby(
            ['split', 'label']).agg(runs=('run_number', 'nunique'),
            observations=('ls_number', 'size'), original_ls=('original_ls', 'sum')).to_csv(
                temporary)
        temporary.replace(split_folder/'split_counts.csv')
    score_mode = 'deviance_max' if spec.KIND == 'gmm' else 'mean'
    basis = None
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        same_data = (saved['experiment'] == spec.NAME and saved['signature'] == context['signature']
                     and saved['run_split'] == dataset['run_split'])
        if not same_data:
            raise ValueError('Saved model uses different data or settings; choose another --output')
        if args.campaign and saved.get('complexity_selection') != dataset['complexity_selection']:
            raise ValueError('Saved model uses a different complexity-selection manifest')
        if saved['settings'] != spec.SETTINGS:
            raise ValueError('Saved model uses different feature/model settings; choose another --output')
        elif (saved.get('score_mode', 'mean') == score_mode
              and saved['quantile'] == THRESHOLD_QUANTILE):
            print(f'Compatible checkpoint preserved: {path}', flush=True)
            return
        else:
            print(f'Compatible NN preserved; recalibrating: {path}', flush=True)
    else:
        saved = None
    if saved is None:
        saved = fit(dataset, context, spec, basis=basis)
        saved.update(split_policy=dataset['split_policy'],
                     training_years=sorted(dataset['frame'].loc[context['train']].dataset.str.extract(
                         r'/Run(20\d\d)')[0].astype(int).unique().tolist()))
    from src.models.predict import predict_terms
    saved.update(score_mode=score_mode, normalization_quantile=None)
    scales = np.ones(len(saved['me_names'])) if spec.KIND == 'gmm' else None
    if scales is not None:
        saved['me_scales'] = scales
    # The full Validation set also supplied the epoch checks; no separate holdout.
    calibration_rows = np.flatnonzero(dataset['frame'].split.eq('validation'))
    terms = predict_terms(spec, saved, dataset, indices=calibration_rows)
    scores, threshold = calibrate(dataset['frame'], terms, context['calibration'],
                                  scales=scales, quantile=THRESHOLD_QUANTILE)
    reference = scores.loc[context['calibration'], 'anomaly_score'].dropna().to_numpy()
    saved.update(threshold=threshold, quantile=THRESHOLD_QUANTILE,
                 calibration=dict(ls=len(reference), flagged_fraction=float((reference > threshold).mean())))
    folder.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(saved, temporary)
    temporary.replace(path)
    print(f'Checkpoint saved: {path} (threshold={threshold:.6g})', flush=True)


if __name__ == '__main__':
    main()
