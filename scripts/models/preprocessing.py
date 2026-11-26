"""Shared moments, histogram inputs and training-only reference selections."""

import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from scripts.models.config import OUT, PU_COVERAGE_SPLIT_POLICY, SEED


def standardized_inputs(features, mask, scaler):
    """Keep raw Prefits intact and avoid multiple full standardized copies."""
    result = np.empty(features.shape, dtype=np.float32)
    for first in range(0, len(features), 4096):
        last = first+4096
        values = scaler.transform(features[first:last], copy=True)
        values[~mask[first:last]] = 0
        result[first:last] = values
    return result


def prefit_kind(basis, free):
    """Keep legacy cache names and distinguish heterogeneous Gaussian blocks."""
    counts = [len(item['weights']) for item in basis]
    suffix = str(counts[0]) if len(set(counts)) == 1 else '-'.join(map(str, counts))
    return ('free' if free else 'fixed')+suffix


def _prefit_identity(dataset, basis):
    """Hash the actual observations, independent of their quality labels."""
    from scripts.models.shared_gaussian import basis_fingerprint

    data = hashlib.sha256()
    columns = ['dataset', 'run_number', 'ls_number']
    columns += [name for name in ('ls_end', 'n_ls') if name in dataset['frame']]
    data.update(dataset['frame'][columns].to_csv(index=False).encode())
    data.update(json.dumps(dataset.get('ls_grouping'), sort_keys=True).encode())
    for name, histogram in zip(dataset['me_names'], dataset['histograms']):
        histogram = np.ascontiguousarray(histogram)
        data.update(name.encode())
        data.update(f'{histogram.shape}:{histogram.dtype}'.encode())
        data.update(memoryview(histogram))
    return data.hexdigest(), basis_fingerprint(basis)


def _prefit_controls(settings, free):
    controls = dict(version='prefit-v2', free=bool(free),
                    weight_iterations=int(settings['weight_iterations']), prior=0)
    if free:
        from scripts.models.free_gaussian import MAX_COMPONENT_ELEMENTS

        controls.update(iterations=int(settings.get('prefit_iterations', 60)),
                        lr=float(settings.get('prefit_lr', .04)),
                        batch_size=int(settings.get('prefit_batch_size', 512)),
                        device=str(settings.get('prefit_device', 'cpu')),
                        component_element_budget=MAX_COMPONENT_ELEMENTS,
                        max_scale=float(settings.get('max_scale', .5)),
                        tolerance=float(settings.get('prefit_tolerance', 1e-6)),
                        dtype='float32', solver='Adam')
    else:
        controls.update(dtype='float64-EM/float32-output', solver='EM')
    return controls


def _validate_prefit(result, dataset, basis, free):
    rows, n_mes = len(dataset['frame']), len(basis)
    widths = [len(item['weights']) * (3 if free else 1) for item in basis]
    owner = np.repeat(np.arange(n_mes, dtype=np.int64), widths)
    names = [f'{item["stem"]}__g{i}_{kind}' for item in basis
             for kind in (('weight', 'mean', 'log_sigma') if free else ('weight',))
             for i in range(len(item['weights']))]
    features, valid = result['features'], result['valid']
    if (features.shape != (rows, len(owner)) or features.dtype != np.float32
            or valid.shape != (rows, n_mes) or valid.dtype != bool
            or result['feature_me'].dtype != np.int64
            or not np.array_equal(result['feature_me'], owner)
            or list(result['feature_names']) != names):
        raise ValueError('Prefit arrays, ME owners or feature names differ from this dataset')
    for me, histogram in enumerate(dataset['histograms']):
        if not np.array_equal(valid[:, me], histogram.sum(1, dtype=np.int64) > 0):
            raise ValueError('Cached prefit observation mask differs from native counts')
    for first in range(0, rows, 4096):
        observed = valid[first:first + 4096, owner]
        if not np.isfinite(features[first:first + 4096][observed]).all():
            raise ValueError('Nonfinite measured prefit features')


def _cached_prefit(dataset, basis, settings, free, identity=None):
    """Share fixed/free prefit results between training, prediction and models."""
    from scripts.models.shared_gaussian import fit_weights

    identity = _prefit_identity(dataset, basis) if identity is None else identity
    controls = _prefit_controls(settings, free)
    manifest = dict(data_sha256=identity[0], basis_sha256=identity[1],
                    controls=controls, rows=len(dataset['frame']), me_names=dataset['me_names'])
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    kind = prefit_kind(basis, free)
    path = OUT/'dataset'/'prefit'/kind/(key+'.npz')
    use_disk = dataset.get('cache_prefit', True)
    cached = dataset.get('_shape_cache')
    if cached is not None and cached[0] == key:
        return cached[1]
    if use_disk and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as stored:
                if json.loads(str(stored['manifest'].item())) != manifest:
                    raise ValueError('Prefit cache identity differs')
                result = dict(features=stored['features'], valid=stored['valid'],
                              feature_me=stored['feature_me'],
                              feature_names=stored['feature_names'].tolist(),
                              diagnostics=json.loads(str(stored['diagnostics'].item())))
            _validate_prefit(result, dataset, basis, free)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            raise ValueError(f'Invalid prefit cache: {path}; remove it and retry') from error
        print(f'Loaded {kind} prefit cache: {path}', flush=True)
    else:
        parent = dataset.get('_prefit_parent')
        if parent is not None:
            parent_dataset, parent_basis = parent
            if free:
                _cached_prefit(dataset, basis, settings, False, identity)
            whole = _cached_prefit(parent_dataset, parent_basis, settings, free)
            indices = [parent_dataset['me_names'].index(name) for name in dataset['me_names']]
            columns = np.concatenate([np.flatnonzero(whole['feature_me'] == me) for me in indices])
            widths = [len(item['weights'])*(3 if free else 1) for item in basis]
            result = dict(features=whole['features'][:, columns].copy(), valid=whole['valid'][:, indices].copy(),
                          feature_me=np.repeat(np.arange(len(basis), dtype=np.int64), widths),
                          feature_names=[whole['feature_names'][column] for column in columns],
                          diagnostics=[item for item in whole.get('diagnostics', [])
                                       if item.get('me') in dataset['me_names']])
            print(f'Reused independent {kind} prefits for {len(basis)} selected MEs', flush=True)
        elif free:
            from scripts.models.free_gaussian import prefit_free

            fixed = _cached_prefit(dataset, basis, settings, False, identity)
            result = prefit_free(dataset['histograms'], basis, settings,
                                initial_weights=fixed['features'])
        else:
            result = fit_weights(dataset['histograms'], basis,
                                 iterations=settings['weight_iterations'])
        _validate_prefit(result, dataset, basis, free)
        if use_disk:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as handle:
                    temporary = Path(handle.name)
                    np.savez(handle, features=result['features'], valid=result['valid'],
                             feature_me=result['feature_me'],
                             feature_names=np.asarray(result['feature_names']),
                             manifest=json.dumps(manifest, sort_keys=True),
                             diagnostics=json.dumps(result.get('diagnostics', [])))
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f'Saved {kind} prefit cache: {path}', flush=True)
    dataset['_shape_cache'] = (key, result)
    if use_disk:
        dataset.setdefault('prefit_cache', {})[kind] = dict(path=str(path), key=key)
    return result


def _moments(counts, low, high, order=2):
    """Bin-center moments on the signed native axis, rescaled affinely to 0–1.

    Eta is not folded: opposite detector hemispheres remain distinguishable.
    The third feature is population skewness. Empty or zero-variance
    histograms use zero for undefined skewness, following the empty-histogram
    mean/std convention. No bias or low-statistics correction is applied.
    """
    if order not in (2, 3):
        raise ValueError('Expected two or three moments per ME')
    low, high = float(low), float(high)
    edges = np.linspace(low, high, counts.shape[1] + 1, dtype=np.float32)
    centers = (edges[:-1] + edges[1:]) / 2
    positions = (centers - low) / (high - low)
    counts = counts.astype(np.float64)
    totals = counts.sum(axis=1)
    weights = np.divide(counts, totals[:, None], out=np.zeros_like(counts), where=totals[:, None] > 0)
    mean = weights @ positions
    std = np.sqrt((weights * (positions - mean[:, None]) ** 2).sum(axis=1))
    moments = [mean, std]
    if order > 2:
        valid = std > 0
        centered = np.divide(positions - mean[:, None], std[:, None],
                             out=np.zeros_like(weights), where=valid[:, None])
        squared = centered * centered
        moments.append((weights * squared * centered).sum(axis=1))
    return np.column_stack(moments)



def training_context(dataset):
    """Select Good Train/Validation observations and preserve independent Test flags."""
    from scripts.data.dials import fingerprint, validation_roles

    frame = dataset['frame'].copy()
    policy = PU_COVERAGE_SPLIT_POLICY
    if dataset.get('split_policy') != policy:
        raise ValueError('Expected the PU-balanced physical-run split')
    if not frame.eta_entries.gt(0).all():
        raise ValueError('Zero eta-entry LS must be excluded from ML observations')
    reserved = frame.split.isin(('complexity_fit', 'complexity_evaluate', 'train', 'validation'))
    if not frame.loc[reserved, 'quality_pass'].all():
        raise ValueError('A reserved observation fails its campaign quality definition')
    if 'run_role' not in frame or frame.groupby('run_number').run_role.nunique().gt(1).any():
        raise ValueError('Every physical run needs one saved role')
    same_run_test = frame.run_role.ne('test') & frame.split.eq('test')
    if (frame.loc[~same_run_test, 'split'].ne(frame.loc[~same_run_test, 'run_role']).any()
            or frame.loc[same_run_test, 'quality_pass'].any()
            or not frame.loc[same_run_test, 'test_group'].eq('same_run_test').all()
            or frame.loc[same_run_test, 'common_test'].any()
            or not frame.run_role.isin(('complexity_fit', 'complexity_evaluate', 'train', 'validation', 'test')).all()):
        raise ValueError('Only failed-quality LS may enter the additional same-run Test')
    if (frame.common_test & frame.split.ne('test')).any():
        raise ValueError('Common Test data entered fitting or validation')
    roles = validation_roles(frame, quality_split=True, policy=policy)
    train = frame.split.eq('train').to_numpy()
    validation = frame.split.eq('validation').to_numpy()
    if not train.any() or not validation.any():
        raise ValueError('Train and Validation must both be nonempty')
    signature = dict(version='quality-campaign-ls-v2', campaign=dataset['campaign'],
                     data_fingerprint=fingerprint(dataset), seed=SEED,
                     split_policy=policy, validation_policy='shared',
                     selection=('Only selected Good LS from reserved physical runs enter fitting/validation; '
                                'failed-quality LS enter additional same-run Test; PU-covered run holdouts precede LS grouping'),
                     training_ls=int(train.sum()), monitor_runs=roles['monitor_runs'],
                     calibration_runs=roles['calibration_runs'],
                     complexity_fit_runs=dataset['run_split']['complexity_fit'],
                     complexity_evaluate_runs=dataset['run_split']['complexity_evaluate'])
    signature['pu_coverage'] = dataset['pu_coverage']
    if dataset.get('ls_grouping'):
        signature['ls_grouping'] = dataset['ls_grouping']
    return dict(frame=frame, train=train, monitor_indices=np.flatnonzero(validation),
                calibration=validation.copy(), signature=signature)


def model_features(dataset, spec, settings, basis=None):
    """Return targets, observation masks and the ME owning each feature."""
    if spec.KIND == 'moments':
        order = settings.get('moment_order', 2)
        if order not in (2, 3):
            raise ValueError('Expected two or three moments per ME')
        kinds = ('mean', 'std', 'skewness')[:order]
        if order == 2:
            values = np.asarray(dataset['features'], dtype=np.float32)
        else:
            values = np.empty((len(dataset['features']), order * len(dataset['me_names'])), dtype=np.float32)
            for me, (histogram, axis) in enumerate(zip(dataset['histograms'], dataset['axes'])):
                for start in range(0, len(values), 4096):
                    stop = start + 4096
                    values[start:stop, order*me:order*(me+1)] = _moments(
                        histogram[start:stop], axis['low'], axis['high'],
                        order=order)
        totals = dataset.get('totals')
        if totals is None:
            totals = np.column_stack([histogram.sum(axis=1) for histogram in dataset['histograms']])
        mask = np.repeat(np.asarray(totals) > 0, order, axis=1)
        return values, mask, np.repeat(
            np.arange(len(dataset['me_names'])), order), [
            f'{me}__{kind}' for me in dataset['me_names'] for kind in kinds]
    if spec.KIND == 'gmm':
        if basis is None:
            raise ValueError('Density features require a trained basis/reference')
        result = dataset.get('_prefit_override')
        if result is None:
            result = _cached_prefit(dataset, basis, settings, bool(settings.get('free')))
        else:
            # Plotting selects exact rows from the full prefit cache. In
            # particular, GPU free fits must not be repeated in tiny batches.
            _validate_prefit(result, dataset, basis, bool(settings.get('free')))
        owner = result['feature_me']
        return result['features'], result['valid'][:, owner], owner, result['feature_names']
    raise ValueError('Unknown feature representation')
