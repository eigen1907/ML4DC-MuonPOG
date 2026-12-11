"""Score cached LS using a saved model and its fixed Good threshold."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset.build import load_dataset_for_checkpoint
from src.dataset.loader import select_mes
from src.dataset.splits import fingerprint
from src.dataset.grouping import grouping_scope
from src.config import EXPERIMENTS, PREDICT_OUT, output_scope
from src.models.core import THRESHOLD_QUANTILE, load_checkpoint, score_terms, restore_model, threshold_for
from src.models.preprocessing import model_features, standardized_inputs


def evaluation(scores):
    """Compare the common held-out Test separately from extra diagnostic runs."""
    test = scores.loc[scores.split.eq('test')]
    result = {}
    same_run = test.test_group.eq('same_run_test')
    for cohort, selected in (('common_test', test.common_test),
                             ('additional_test', ~test.common_test & ~same_run),
                             ('same_run_test', same_run),
                             ('all_test', np.ones(len(test), dtype=bool))):
        table = test.loc[selected]
        labels = {}
        for label in ('good', 'bad', 'unknown'):
            rows = table.loc[table.label.eq(label)]
            valid = np.isfinite(rows.anomaly_score)
            flags = rows.loc[valid, 'flagged'].fillna(False).to_numpy(dtype=bool)
            labels[label] = dict(total_ls=len(rows), scored=int(valid.sum()),
                                 unscored=int((~valid).sum()), flagged=int(flags.sum()),
                                 fraction=float(flags.mean()) if len(flags) else None)
        result[cohort] = labels
    return result


def predict_weights(spec, saved, features, mask, *, model=None):
    """Predict Gaussian parameters without observing the target ME."""
    scaled = saved['scaler'].transform(features)
    inputs = torch.from_numpy(np.where(mask, scaled, 0).astype(np.float32))
    model = restore_model(spec, saved) if model is None else model
    with torch.inference_mode():
        if saved['settings'].get('masked'):
            owners = np.asarray(saved['feature_me'])
            observed = torch.from_numpy(np.column_stack([
                mask[:, owners == me].any(1) for me in range(len(saved['me_names']))]))
            predicted = np.empty_like(features, dtype=np.float32)
            for me in range(len(saved['me_names'])):
                columns = owners == me
                predicted[:, columns] = model(inputs, observed, me).numpy()[:, columns]
        else:
            predicted = model(inputs).numpy()
    return saved['scaler'].inverse_transform(predicted)


def decode_predictions(predicted, basis, executor):
    """Decode the predicted mixtures on four independent row chunks."""
    from src.prefit.free_gaussian import decode_free

    bounds = np.linspace(0, len(predicted), 5, dtype=int)
    slices = [slice(first, last) for first, last in zip(bounds[:-1], bounds[1:]) if last > first]

    def decode(rows):
        return decode_free(predicted[rows], basis)

    pieces = list(executor.map(decode, slices))
    return [np.concatenate([piece[me] for piece in pieces]) for me in range(len(basis))]


def predict_terms(spec, saved, dataset, *, return_diagnostics=False, indices=None):
    if (saved['me_names'] != dataset['me_names'] or len(saved['axes']) != len(dataset['axes'])
            or any(not np.array_equal(old['edges'], current['edges'])
                   for old, current in zip(saved['axes'], dataset['axes']))):
        raise ValueError('Input MEs or histogram axes differ from the checkpoint')
    features, mask, owners, names = model_features(dataset, spec, saved['settings'], basis=saved.get('basis'))
    if list(names) != saved['features'] or not np.array_equal(owners, saved['feature_me']):
        raise ValueError('Feature names/order differ from the checkpoint')
    inputs = torch.from_numpy(standardized_inputs(features, mask, saved['scaler']))
    if inputs.shape[1] != saved['input_dim']:
        raise ValueError('Feature count differs from the checkpoint')
    model = restore_model(spec, saved)
    n_mes = len(dataset['me_names'])
    terms = np.full((len(inputs), n_mes), np.nan)
    gaussian_model = spec.KIND == 'gmm'
    if gaussian_model and (saved['settings'].get('loss') != 'input_histogram_deviance'
                           or saved.get('score_mode') != 'deviance_max'):
        raise ValueError('Expected raw count-deviance GMM checkpoint (deviance_max)')
    diagnostic_keys = ('pearson', 'p_deviance', 'p_pearson', 'expected_low_fraction', 'native_count') if gaussian_model else ()
    diagnostics = ({key: np.full_like(terms, np.nan) for key in diagnostic_keys}
                   if return_diagnostics else {})
    rows = np.flatnonzero(mask.any(1))
    wanted = None
    if indices is not None:
        indices = np.asarray(indices)
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                or (indices < 0).any() or (indices >= len(inputs)).any()
                or len(np.unique(indices)) != len(indices)):
            raise ValueError('Expected unique in-range observation indices')
        wanted = np.zeros(len(inputs), dtype=bool)
        wanted[indices] = True
    batch_size = saved['settings']['batch_size']
    pool = ThreadPoolExecutor(max_workers=4) if spec.KIND == 'gmm' else nullcontext(None)
    with torch.inference_mode(), pool as executor:
        for first in range(0, len(rows), batch_size):
            selected = rows[first:first + batch_size]
            # Preserve the full-data NN batch shape for exact calibration replay.
            # Skip unrelated batches; only requested rows are returned below.
            if wanted is not None and not wanted[selected].any():
                continue
            if spec.KIND == 'gmm':
                from src.prefit.histogram_statistics import count_statistics, deviance

                parameters = predict_weights(spec, saved, features[selected], mask[selected], model=model)
                probabilities = decode_predictions(parameters, saved['basis'], executor)
                for me, probability in enumerate(probabilities):
                    counts = dataset['histograms'][me][selected]
                    observed = counts.sum(1) > 0
                    if diagnostics:
                        statistics = count_statistics(counts, probability)
                        for key, values in diagnostics.items():
                            values[selected, me] = statistics[key]
                        value = statistics['deviance']
                    else:
                        value = deviance(counts, probability)
                    terms[selected, me] = np.where(observed, value, np.nan)
            else:
                predicted = model(inputs[selected]).numpy()
                errors = (predicted - inputs[selected].numpy()) ** 2
                for me in range(n_mes):
                    columns = np.asarray(owners) == me
                    observed = mask[selected][:, columns]
                    counts = observed.sum(1)
                    terms[selected, me] = np.divide(
                        np.where(observed, errors[:, columns], 0).sum(1), counts,
                        out=np.full(len(selected), np.nan), where=counts > 0)
    if wanted is not None:
        terms[~wanted] = np.nan
        for values in diagnostics.values():
            values[~wanted] = np.nan
    return (terms, diagnostics) if return_diagnostics else terms


def predict(checkpoint, data, output=None, *, years=None, prompt_reco=False, reuse=False):
    spec, saved, checkpoint = load_checkpoint(checkpoint)
    cut = threshold_for(checkpoint, saved, spec)
    relative = output_scope(grouping_scope(saved.get('ls_grouping')), campaign=saved['campaign']) / spec.NAME
    output = Path(output) if output is not None else PREDICT_OUT/relative
    existing = any((output/name).exists() for name in ('scores.parquet', 'metrics.json'))
    if existing and not reuse:
        raise FileExistsError(f'Saved predictions exist: {output}')
    if existing and not all((output/name).is_file() for name in ('scores.parquet', 'metrics.json')):
        raise ValueError(f'Incomplete prediction snapshot: {output}')
    dataset = load_dataset_for_checkpoint(saved, data=data, years=years, prompt_reco=prompt_reco)
    dataset = select_mes(dataset, saved['me_names'])
    identity = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    data_fingerprint=fingerprint(dataset), prompt_reco=prompt_reco,
                    threshold=cut)
    if existing:
        metadata = json.loads((output/'metrics.json').read_text())
        if any(metadata.get(key) != value for key, value in identity.items()):
            raise ValueError('Saved predictions use different data/model/settings')
        print(f'Compatible predictions preserved: {output}', flush=True)
        return pd.read_parquet(output/'scores.parquet')
    terms, diagnostics = predict_terms(spec, saved, dataset, return_diagnostics=True,
        indices=np.flatnonzero(dataset['frame'].split.isin(('train', 'validation', 'test'))))
    values = score_terms(terms, saved)
    # A training process started before a quantile change may finish with the
    # previous setting. Reuse its NN and calibrate on its original Validation.
    if saved.get('quantile') != THRESHOLD_QUANTILE:
        frame = dataset['frame']
        calibration = (frame.split.eq('validation') & frame.quality_pass
                       & frame.run_number.isin(saved['signature']['calibration_runs'])).to_numpy()
        reference = values[calibration & np.isfinite(values)]
        if not len(reference):
            raise ValueError('No finite Good Validation scores for recalibration')
        cut = float(np.quantile(reference, THRESHOLD_QUANTILE))
        if not np.isfinite(cut) or cut <= 0:
            raise ValueError('Expected a positive finite Good Validation threshold')
        saved.update(threshold=cut, quantile=THRESHOLD_QUANTILE,
                     calibration=dict(ls=len(reference), flagged_fraction=float((reference > cut).mean())))
        temporary = checkpoint.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(checkpoint)
        identity.update(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        threshold=cut)
        print(f'Checkpoint recalibrated to {THRESHOLD_QUANTILE:.0%}: {checkpoint}', flush=True)
    scores = dataset['frame'].assign(anomaly_score=values)
    for me in range(terms.shape[1]):
        scores[f'term_{me}'] = terms[:, me]
        for key, diagnostic_values in diagnostics.items():
            scores[f'{key}_{me}'] = diagnostic_values[:, me]
    scores['flagged'] = pd.array(np.where(np.isfinite(values), values > cut, None), dtype='boolean')
    output.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output/'scores.parquet', index=False)
    metrics = dict(experiment=spec.NAME, description=EXPERIMENTS[spec.NAME],
                   quantile=saved.get('quantile', THRESHOLD_QUANTILE), signature=saved['signature'],
                   checkpoint=os.path.relpath(checkpoint.resolve(), output.resolve()),
                   years=sorted(scores.dataset.str.extract(r'/Run(20\d\d)')[0].astype(int).unique().tolist()),
                   settings=saved['settings'], calibration=saved['calibration'],
                   score_mode=saved.get('score_mode', 'mean'),
                   me_scales=np.asarray(saved['me_scales']).tolist() if 'me_scales' in saved else None,
                   basis_sha256=saved.get('basis_sha256'),
                   split_policy=saved['split_policy'],
                   excluded_zero_eta_ls=dataset['excluded_zero_eta_ls'],
                   excluded_seen_run_ls=dataset.get('excluded_seen_run_ls', 0),
                   ls_grouping=dataset.get('ls_grouping'),
                   grouping_summary=dataset.get('grouping_summary'),
                   prefit_cache=dataset.get('prefit_cache', {}),
                   observation_unit='ls_group' if dataset.get('ls_grouping') else 'ls',
                   split_counts={str(k): int(v) for k, v in scores.split.value_counts().items()},
                   evaluation=evaluation(scores), **identity)
    if saved.get('campaign'):
        metrics.update(campaign=saved['campaign'], complexity_selection=saved['complexity_selection'])
    if spec.KIND == 'gmm':
        metrics['count_statistics'] = dict(
            target='Raw native-bin ME counts; expected counts = native_count * Predict probability',
            score='Maximum ME total Input–Predict deviance',
            pvalue='RAW deviance/Pearson diagnostic chi-square survival probability with native_bins - 1 degrees of freedom',
            limitation='Not calibrated detector-quality probabilities; sparse counts, model error and inter-ME correlations require validation',
            expected_low_fraction='Fraction of native bins with expected count below 5')
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    unit = 'LS groups' if dataset.get('ls_grouping') else 'LS'
    print(f'Saved {len(scores):,} {unit} to {output}; fixed threshold = {cut:.6g}', flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--years', type=int, nargs='+')
    parser.add_argument('--prompt-reco', action='store_true')
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    predict(args.checkpoint, args.data, args.output, years=args.years,
            prompt_reco=args.prompt_reco, reuse=args.reuse)


if __name__ == '__main__':
    main()
