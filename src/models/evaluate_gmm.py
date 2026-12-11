"""Evaluate masked GMM deviance model and build the fixed Train reference baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.dataset.build import load_dataset_for_checkpoint
from src.dataset.loader import select_mes
from src.dataset.splits import fingerprint, matching_cached_rows
from src.dataset.grouping import grouping_scope
from src.config import (CAMPAIGNS, DEFAULT_CAMPAIGN, DIALS, GMM_AE, IDS, MAIN_PREDICTIONS,
                        PLOTS_MODEL_OUT, PREDICT_OUT, REFERENCE_SCORE, SUMMARY_OUT, TRAIN_OUT,
                        output_scope)
from src.models.core import NORMALIZATION_QUANTILE, THRESHOLD_QUANTILE, load_checkpoint, normalized_max, score_terms
from src.plotting.models.scores import history_for, plot_stage, quality_labels


DIAGNOSTIC_PREFIXES = ('term_', 'pearson_', 'p_deviance_',
                       'p_pearson_', 'expected_low_fraction_', 'native_count_')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def roles(frame, saved):
    validation = frame.split.eq('validation') & frame.quality_pass
    monitor = (validation & frame.run_number.isin(saved['signature']['monitor_runs'])).to_numpy()
    calibration = (validation & frame.run_number.isin(saved['signature']['calibration_runs'])).to_numpy()
    if not monitor.any() or not calibration.any():
        raise ValueError('Expected nonempty Good Validation observations')
    if saved['signature'].get('validation_policy') == 'shared':
        if not np.array_equal(monitor, validation) or not np.array_equal(calibration, validation):
            raise ValueError('Shared Validation must use all Good Validation observations')
    elif (monitor & calibration).any():
        raise ValueError('Legacy monitoring and calibration runs must remain disjoint')
    return monitor, calibration


def normal_scales(terms, monitor):
    scales = np.nanquantile(terms[monitor], NORMALIZATION_QUANTILE, axis=0)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Every ME needs a positive finite Good-monitoring error scale')
    return scales


def threshold(values, calibration, quantile=THRESHOLD_QUANTILE):
    if not np.isfinite(quantile) or not 0 < quantile < 1:
        raise ValueError('Expected a calibration quantile in (0, 1)')
    selected = values[calibration & np.isfinite(values)]
    cut = float(np.quantile(selected, quantile)) if len(selected) else np.nan
    if not np.isfinite(cut) or cut <= 0:
        raise ValueError('Expected a positive finite Good-calibration threshold')
    return cut


def validate_flags(frame, values, cut):
    """Complexity observations are retained for provenance and remain unscored."""
    observed = np.isfinite(values)
    np.testing.assert_array_equal(frame.loc[observed, 'flagged'].to_numpy(bool), values[observed] > cut)
    if not frame.loc[~observed, 'flagged'].isna().all():
        raise ValueError('Unscored observations must have missing flags')


def summary(frame, values, cut, mode):
    labels = quality_labels(frame).to_numpy()
    test = frame.split.eq('test').to_numpy() & np.isfinite(values)
    flagged = values > cut
    weights = frame.n_ls.to_numpy() if 'n_ls' in frame else np.ones(len(frame), dtype=int)
    if 'common_test' not in frame:
        raise ValueError('Expected a saved common-Test physical-run flag')
    common = frame.common_test.to_numpy(bool)
    same_run = frame.test_group.eq('same_run_test').to_numpy()
    rows = []
    categories = ['Good']
    if 'rr_muon6_pass' in frame:
        categories.extend(['Good (Muon-6 GOOD)', 'Good (Muon-6 Fail)'])
    categories.extend(['RR-muon Bad', 'DCS-only Bad', 'RR-muon Unknown', '2026C Good'])
    for cohort, members in (('common_test', common), ('additional_test', ~common & ~same_run),
                            ('same_run_test', same_run),
                            ('all_test', np.ones(len(frame), dtype=bool))):
        for unit, weight in (('observations', np.ones(len(frame), dtype=int)), ('original_ls', weights)):
            for label in categories:
                if label == 'Good (Muon-6 GOOD)':
                    selected = test & members & (labels == 'Good') & frame.rr_muon6_pass.to_numpy(bool)
                elif label == 'Good (Muon-6 Fail)':
                    selected = test & members & (labels == 'Good') & ~frame.rr_muon6_pass.to_numpy(bool)
                elif label == '2026C Good':
                    selected = test & members & (labels == 'Good') & frame.era.eq('2026C').to_numpy()
                else:
                    selected = test & members & (labels == label)
                total = int(weight[selected].sum())
                count = int(weight[selected & flagged].sum())
                rows.append(dict(cohort=cohort, score=mode, unit=unit, quality=label, threshold=cut,
                    total=total, flagged=count, flag_fraction=count/total if total else None))
    return rows


def paired_summary(frame, baseline, cut, baseline_cut):
    """Compare frozen thresholds on exactly the same blind Test observations."""
    current = frame.loc[frame.split.eq('test') & frame.common_test].copy()
    if current.empty:
        raise ValueError('The PU-coverage campaign has no paired blind Test observations')
    old = baseline.loc[baseline.split.eq('test')
                       & baseline.run_number.isin(current.run_number)].copy()
    grouped = 'ls_end' in current
    if grouped != ('ls_end' in old):
        raise ValueError('Paired comparison requires the same LS grouping')
    keys = IDS + (['ls_end'] if grouped else [])
    if current.duplicated(keys).any() or old.duplicated(keys).any():
        raise ValueError('Paired comparison requires unique observation identities')
    current = current.sort_values(keys).reset_index(drop=True)
    old = old.sort_values(keys).reset_index(drop=True)
    if not np.array_equal(current[keys].to_numpy(), old[keys].to_numpy()):
        raise ValueError('Baseline and new blind Test LS intervals differ')
    labels = quality_labels(current).to_numpy()
    np.testing.assert_array_equal(labels, quality_labels(old).to_numpy())
    weights = current.n_ls.to_numpy(int) if grouped else np.ones(len(current), dtype=int)
    old_weights = old.n_ls.to_numpy(int) if grouped else np.ones(len(old), dtype=int)
    np.testing.assert_array_equal(weights, old_weights)
    np.testing.assert_array_equal(current.eta_entries, old.eta_entries)
    for table, threshold_value in ((current, cut), (old, baseline_cut)):
        values = table.anomaly_score.to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError('Every paired Test observation must have a finite frozen score')
        validate_flags(table, values, threshold_value)
    flagged = current.flagged.to_numpy(bool)
    old_flagged = old.flagged.to_numpy(bool)
    rows = []
    for unit, weight in (('observations', np.ones(len(current), dtype=int)), ('original_ls', weights)):
        for label in ('Good', 'RR-muon Bad', 'DCS-only Bad', 'RR-muon Unknown', '2026C Good'):
            selected = labels == ('Good' if label == '2026C Good' else label)
            if label == '2026C Good':
                selected &= current.era.eq('2026C').to_numpy()
            total = int(weight[selected].sum())
            before = int(weight[selected & old_flagged].sum())
            after = int(weight[selected & flagged].sum())
            rows.append(dict(unit=unit, quality=label,
                runs=int(current.loc[selected, 'run_number'].nunique()), total=total,
                baseline_flagged=before, new_flagged=after,
                baseline_fraction=before/total if total else None,
                new_fraction=after/total if total else None,
                both_flagged=int(weight[selected & old_flagged & flagged].sum()),
                only_baseline_flagged=int(weight[selected & old_flagged & ~flagged].sum()),
                only_new_flagged=int(weight[selected & ~old_flagged & flagged].sum()),
                neither_flagged=int(weight[selected & ~old_flagged & ~flagged].sum()),
                baseline_threshold=baseline_cut, new_threshold=cut))
    return pd.DataFrame(rows)


def compare_baseline(summary_dir, metadata, frame, saved):
    """Keep the original campaign immutable; never recalibrate on paired Test."""
    if saved['campaign'] == DEFAULT_CAMPAIGN:
        return
    campaign, experiment = DEFAULT_CAMPAIGN, saved['experiment']
    scope = output_scope(grouping_scope(saved.get('ls_grouping')), campaign=campaign)
    baseline = PREDICT_OUT/scope/experiment
    paths = (baseline/'metrics.json', baseline/'scores.parquet')
    summary_dir.mkdir(parents=True, exist_ok=True)
    status_path = summary_dir/'baseline_comparison.json'
    if not all(path.is_file() for path in paths):
        (summary_dir/'baseline_comparison.csv').unlink(missing_ok=True)
        status_path.write_text(json.dumps(dict(status='baseline_pending', baseline=str(baseline),
            reason='Matching baseline predictions are not available yet; no model was refitted'), indent=2)+'\n')
        print(f'Paired baseline comparison deferred: {baseline}', flush=True)
        return
    record = json.loads(paths[0].read_text())
    _, original, checkpoint = load_checkpoint(baseline/record['checkpoint'])
    protected = {path: sha256(path) for path in (*paths, checkpoint)}
    if (record.get('campaign') != campaign or original['campaign'] != campaign
            or record['experiment'] != experiment or original['experiment'] != experiment
            or record['quantile'] != saved['quantile'] or original['quantile'] != saved['quantile']
            or record['checkpoint_sha256'] != protected[checkpoint]
            or record['threshold'] != original['threshold']):
        raise ValueError('Baseline predictions do not match the frozen experiment and calibration')
    old = pd.read_parquet(paths[1])
    blind = set(frame.loc[frame.split.eq('test') & frame.common_test, 'run_number'])
    old_blind = set(old.loc[old.split.eq('test') & old.common_test, 'run_number'])
    if old_blind != blind or (record.get('data_fingerprint') != metadata.get('data_fingerprint')
            and old.loc[old.split.eq('test') & old.common_test].shape[0] != frame.loc[frame.split.eq('test') & frame.common_test].shape[0]):
        (summary_dir/'baseline_comparison.csv').unlink(missing_ok=True)
        status_path.write_text(json.dumps(dict(status='baseline_incompatible', baseline=str(baseline),
            reason='Saved baseline uses a different dataset population or common-Test holdout; comparison deferred'), indent=2)+'\n')
        print(f'Paired baseline comparison deferred (different dataset): {baseline}', flush=True)
        return
    for name, model in (('new', saved), ('baseline', original)):
        developing = set().union(*(set(runs) for role, runs in model['run_split'].items() if role != 'test'))
        if blind & developing:
            raise ValueError(f'Paired Test overlaps {name} fitting or validation runs')
    comparison = paired_summary(frame, old, saved['threshold'], original['threshold'])
    comparison.to_csv(summary_dir/'baseline_comparison.csv', index=False)
    status_path.write_text(json.dumps(dict(status='complete', baseline=str(baseline),
        campaign=saved['campaign'], experiment=saved['experiment'], quantile=saved['quantile'],
        cohort='Identical LS intervals in both frozen physical-run Test holdouts',
        original_ls='Each group flag is applied to all of its constituent LS',
        threshold_policy='Each model keeps its own frozen Good-calibration threshold; no Test tuning',
        baseline_sources_sha256={str(path): digest for path, digest in protected.items()},
        current_checkpoint_sha256=metadata['checkpoint_sha256'],
        paired_runs=len(blind)), indent=2)+'\n')
    for path, digest in protected.items():
        if sha256(path) != digest:
            raise AssertionError(f'Frozen baseline changed: {path}')
    print(f'Paired baseline comparison saved: {summary_dir}/baseline_comparison.csv', flush=True)


def write_scales(path, names, scales, terms, monitor):
    pd.DataFrame(dict(ME=names, normal_MSE_q975=scales,
        observed_monitoring_points=np.isfinite(terms[monitor]).sum(0))).to_csv(path, index=False)


def validate_statistics(saved, frame, terms):
    """Check the raw-count score and its explicitly approximate chi-square p-values."""
    train = np.flatnonzero(frame.split.eq('train'))
    evaluated = frame.split.isin(('train', 'validation', 'test')).to_numpy()
    if (saved['settings'].get('loss') != 'input_histogram_deviance'
            or saved['quantile'] != THRESHOLD_QUANTILE or saved['training_ls'] != len(train)
            or not frame.iloc[train].quality_pass.all()
            or not frame.iloc[train].campaign_pass.all()):
        raise ValueError('Expected raw-count deviance trained only on selected Good observations')
    for me, axis in enumerate(saved['axes']):
        raw = frame[f'term_{me}'].to_numpy(float)
        native_count = frame[f'native_count_{me}'].to_numpy(float)
        observed = evaluated & (native_count > 0)
        if (not np.isfinite(native_count[evaluated]).all()
                or (native_count[evaluated] < 0).any()
                or np.isfinite(native_count[~evaluated]).any()):
            raise ValueError('Expected native counts only on Anomaly Train/Validation/Test observations')
        np.testing.assert_array_equal(np.isfinite(terms[:, me]), observed)
        np.testing.assert_array_equal(np.isfinite(raw), observed)
        if (terms[observed, me] < 0).any():
            raise ValueError('Deviance must be nonnegative')
        dof = len(axis['edges'])-2
        if dof < 1:
            raise ValueError('Chi-square diagnostics need at least two native bins')
        for statistic, p_column in ((raw, f'p_deviance_{me}'),
                                    (frame[f'pearson_{me}'].to_numpy(float), f'p_pearson_{me}')):
            np.testing.assert_array_equal(np.isfinite(statistic), observed)
            if (statistic[observed] < 0).any():
                raise ValueError('Count statistics must be nonnegative')
            np.testing.assert_allclose(frame[p_column], chi2.sf(statistic, dof),
                                       rtol=1e-12, atol=1e-15, equal_nan=True)
        low = frame[f'expected_low_fraction_{me}'].to_numpy(float)
        np.testing.assert_array_equal(np.isfinite(low), observed)
        if ((low[observed] < 0) | (low[observed] > 1)).any():
            raise ValueError('Expected a fraction of sparse expected bins in [0, 1]')


def reference_scores(source, metadata, frame, saved, checkpoint, scope):
    from src.models.specs.model_00_ref_score import reference_terms

    output = PREDICT_OUT/scope/REFERENCE_SCORE
    output.mkdir(parents=True, exist_ok=True)
    summary_dir = SUMMARY_OUT/scope/REFERENCE_SCORE
    summary_dir.mkdir(parents=True, exist_ok=True)
    model_output = TRAIN_OUT/scope/REFERENCE_SCORE
    reference_path = model_output/'reference.npz'
    arrays = {}
    for i, (basis, axis) in enumerate(zip(saved['basis'], saved['axes'])):
        arrays[f'template_{i}'] = basis['probabilities'] @ basis['weights']
        arrays[f'edges_{i}'] = np.asarray(axis['edges'])
    reference_matches = False
    if reference_path.is_file():
        with np.load(reference_path) as reference:
            reference_matches = (set(reference.files) == set(arrays)
                and all(np.array_equal(reference[key], value) for key, value in arrays.items()))
    identity = dict(source_checkpoint_sha256=sha256(checkpoint),
                    source_scores_sha256=sha256(source/'scores.parquet'),
                    data_fingerprint=metadata['data_fingerprint'],
                    scoring='fixed_train_reference_normalized_max_v1')
    metrics_path, score_path = output/'metrics.json', output/'scores.parquet'
    reusable = False
    if metrics_path.is_file() and score_path.is_file():
        old = json.loads(metrics_path.read_text())
        # The reference depends on native data and the Train template, not
        # on NN weights, its objective, or the GMM prediction diagnostics.
        reusable = (reference_matches and old.get('scores_sha256') == sha256(score_path)
            and old.get('data_fingerprint') == metadata['data_fingerprint']
            and old.get('signature') == saved['signature']
            and old.get('split_policy') == saved['split_policy']
            and old.get('ls_grouping') == saved.get('ls_grouping')
            and old.get('scoring') == identity['scoring']
            and old.get('quantile') == THRESHOLD_QUANTILE
            and old.get('normalization_quantile') == NORMALIZATION_QUANTILE
            and (model_output/'scoring.json').is_file())
    columns = [name for name in frame if name not in ['anomaly_score', 'flagged']
               and not name.startswith(DIAGNOSTIC_PREFIXES)]
    if reusable:
        scores = pd.read_parquet(score_path)
        if not matching_cached_rows(scores, frame[columns]):
            raise ValueError('Reference snapshot and GMM source rows differ')
        terms = scores[[f'term_{i}' for i in range(len(saved['me_names']))]].to_numpy(float)
        print(f'Compatible reference terms reused: {output}', flush=True)
    else:
        dataset = load_dataset_for_checkpoint(saved, data=DIALS, years=metadata['years'],
                                              prompt_reco=metadata['prompt_reco'])
        dataset = select_mes(dataset, saved['me_names'])
        if (fingerprint(dataset) != metadata['data_fingerprint']
                or not dataset['frame'][columns].equals(frame[columns])):
            raise ValueError('Cached data no longer match the frozen prediction snapshot')
        terms = reference_terms(dataset, saved['basis'])
        terms[~frame.split.isin(('train', 'validation', 'test')).to_numpy()] = np.nan
    monitor, calibration = roles(frame, saved)
    scales = normal_scales(terms, monitor)
    values = normalized_max(terms, scales)
    cut = threshold(values, calibration)
    if reusable:
        np.testing.assert_allclose(scores.anomaly_score, values, rtol=1e-12, atol=1e-12)
        validate_flags(scores, values, cut)
        np.testing.assert_allclose(old['threshold'], cut, rtol=1e-12, atol=0)
        plot_stage(scores, None, cut, PLOTS_MODEL_OUT/scope/REFERENCE_SCORE,
                   me_names=saved['me_names'], me_scales=scales, campaign=saved['campaign'])
        print(f'Compatible reference snapshot preserved: {output}', flush=True)
        return
    scores = frame[columns].assign(anomaly_score=values,
        flagged=pd.array(np.where(np.isfinite(values), values > cut, None), dtype='boolean'))
    for me in range(terms.shape[1]):
        scores[f'term_{me}'] = terms[:, me]
    scores.to_parquet(score_path, index=False)
    write_scales(summary_dir/'scales.csv', saved['me_names'], scales, terms, monitor)
    pd.DataFrame(summary(frame, values, cut, REFERENCE_SCORE)).assign(quantile=THRESHOLD_QUANTILE).to_csv(
        summary_dir/'summary.csv', index=False)
    record = dict(experiment=REFERENCE_SCORE, description='Fixed Good-Train GMM reference; no AE inference',
        campaign=saved['campaign'],
        checkpoint=os.path.relpath(checkpoint.resolve(), output.resolve()), quantile=THRESHOLD_QUANTILE,
        normalization_quantile=NORMALIZATION_QUANTILE, score_mode='norm_max',
        threshold=cut, years=metadata['years'], prompt_reco=metadata['prompt_reco'],
        signature=saved['signature'], split_policy=saved['split_policy'],
        ls_grouping=saved.get('ls_grouping'), grouping_summary=saved.get('grouping_summary'),
        observation_unit=metadata.get('observation_unit', 'ls_group' if saved.get('ls_grouping') else 'ls'),
        calibration=dict(ls=int(calibration.sum()),
        flagged_fraction=float((values[calibration] > cut).mean())),
        scores_sha256=sha256(score_path), **identity)
    from src.models.predict import evaluation

    record['evaluation'] = evaluation(scores)
    record['complexity_selection'] = saved['complexity_selection']
    metrics_path.write_text(json.dumps(record, indent=2)+'\n')
    model_output.mkdir(parents=True, exist_ok=True)
    if reference_path.is_file():
        with np.load(reference_path) as reference:
            if set(reference.files) != set(arrays):
                raise ValueError('Stored reference arrays differ from the source Train basis')
            for key, value in arrays.items():
                np.testing.assert_array_equal(reference[key], value)
    else:
        np.savez(reference_path, **arrays)
    scoring = dict(me_names=saved['me_names'], me_scales=scales.tolist(), threshold=cut,
        campaign=saved['campaign'],
        quantile=THRESHOLD_QUANTILE, normalization_quantile=NORMALIZATION_QUANTILE,
        score_mode='norm_max', run_split=saved['run_split'], split_policy=saved['split_policy'],
        validation_roles={key: saved['signature'][key] for key in ('monitor_runs', 'calibration_runs')},
        ls_grouping=saved.get('ls_grouping'), **identity)
    scoring['complexity_selection'] = saved['complexity_selection']
    (model_output/'scoring.json').write_text(json.dumps(scoring, indent=2)+'\n')
    plot_stage(scores, None, cut, PLOTS_MODEL_OUT/scope/REFERENCE_SCORE,
               me_names=saved['me_names'], me_scales=scales, campaign=saved['campaign'])
    print(f'Reference-only results saved: {output} (threshold={cut:.6g})', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=MAIN_PREDICTIONS, help='GMM prediction directory')
    args = parser.parse_args()
    source = args.input
    metadata = json.loads((source/'metrics.json').read_text())
    spec, saved, checkpoint = load_checkpoint(source/metadata['checkpoint'])
    settings = dict(spec.SETTINGS)
    if spec.KIND == 'gmm':
        selection = saved['complexity_selection']
        counts = [len(item['weights']) for item in saved['basis']]
        if (saved['campaign'] not in CAMPAIGNS or selection['campaign'] != saved['campaign']
                or selection['me_names'] != saved['me_names']
                or selection['components'] != counts):
            raise ValueError('Selected Gaussian counts differ from the saved campaign')
        settings['components'] = counts
    if (spec.KIND != 'gmm' or spec.NAME != GMM_AE
            or metadata.get('experiment') != spec.NAME
            or saved.get('score_mode') != 'deviance_max' or saved['settings'] != settings
            or metadata.get('campaign') != saved.get('campaign')
            or sha256(checkpoint) != metadata['checkpoint_sha256']
            or metadata.get('quantile') != saved.get('quantile')
            or saved.get('quantile') != THRESHOLD_QUANTILE
            or metadata.get('score_mode') != saved.get('score_mode')):
        raise ValueError('Expected 02_ae_gmm predictions matching the current calibration quantile')
    protected = {path: sha256(path) for path in (checkpoint, source/'scores.parquet', source/'metrics.json')}
    frame = pd.read_parquet(source/'scores.parquet')
    scope = output_scope(grouping_scope(saved.get('ls_grouping')), campaign=saved['campaign'])
    _, calibration = roles(frame, saved)
    terms = frame[[f'term_{i}' for i in range(len(saved['me_names']))]].to_numpy(float)
    validate_statistics(saved, frame, terms)
    scales = np.ones(terms.shape[1])
    np.testing.assert_allclose(scales, saved['me_scales'], rtol=1e-12, atol=0)
    values = score_terms(terms, saved)
    cut = saved['threshold']
    if not np.isclose(metadata['threshold'], cut, rtol=1e-12, atol=0):
        raise ValueError('Prediction metadata and checkpoint thresholds differ')
    np.testing.assert_allclose(values, frame.anomaly_score, rtol=1e-12, atol=1e-12)
    if not np.isclose(threshold(values, calibration), cut, rtol=1e-12, atol=0):
        raise ValueError('Good calibration does not reproduce the saved threshold')
    validate_flags(frame, values, cut)
    summary_dir = SUMMARY_OUT/scope/spec.NAME
    summary_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary(frame, values, cut, saved['score_mode'])).assign(quantile=saved['quantile']).to_csv(
        summary_dir/'summary.csv', index=False)
    plot_stage(frame, history_for(checkpoint), cut, PLOTS_MODEL_OUT/scope/spec.NAME,
               me_names=saved['me_names'], me_scales=saved['me_scales'], campaign=saved['campaign'])
    reference_scores(source, metadata, frame, saved, checkpoint, scope)
    compare_baseline(summary_dir, metadata, frame, saved)
    for path, digest in protected.items():
        if sha256(path) != digest:
            raise AssertionError(f'Frozen source changed: {path}')
    print(f'GMM plots saved: {PLOTS_MODEL_OUT / scope / spec.NAME}', flush=True)


if __name__ == '__main__':
    main()
