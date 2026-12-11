"""Select per-observation Gaussian complexity using independent physical runs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.config import (CAMPAIGNS, DEFAULT_CAMPAIGN, DIALS, IDS,
                        PLOTS_MODEL_OUT, PREFIT_OUT, SEED, SPLIT_POLICY)
from src.prefit.free_gaussian import MAX_COMPONENT_ELEMENTS, decode_free, prefit_free
from src.prefit.gaussian import fit_reference
from src.prefit.histogram_statistics import deviance
from src.models.specs.model_02_ae_gmm import SETTINGS


ROLES = ('complexity_fit', 'complexity_evaluate')
CANDIDATES = (2, 4, 8, 16, 32)
SELECTION_RULE = 'minimum equal-physical-run mean held-out deviance per entry; exact ties choose the smallest K'
PU_SAMPLING_POLICY = 'one-per-populated-PU-bin-and-physical-run-then-balanced-eta-quantiles-v1'


def _metadata_hashes(frame):
    """Record the exact cached metadata snapshots used by the campaign."""
    years = sorted(int(y) for y in frame.dataset.str.extract(r'/Run(20\d\d)')[0].dropna().unique())
    if not years:
        return {}
    from src.dataset.loader import quality_sources
    from src.dataset.metadata_io import oms_ls_path, oms_ls_sha256

    hashes = quality_sources(years)
    oms_years = [y for y in years if oms_ls_path(y).is_file()]
    if oms_years:
        hashes.update(oms_ls_sha256(oms_years))
    return hashes


def selection_source_fingerprint(dataset):
    """Hash native selection runs, histograms, axes and cached metadata."""
    frame = dataset['frame']
    selected = frame.split.isin(ROLES)
    if not all(frame.split.eq(role).any() for role in ROLES):
        raise ValueError('Both independent complexity-fit and complexity-evaluation runs are required')
    columns = IDS+['split', 'eta_entries', 'quality_pass']
    digest = hashlib.sha256(frame.loc[selected, columns].to_csv(index=False).encode())
    digest.update(json.dumps(dataset['axes'], sort_keys=True,
                             default=lambda value: np.asarray(value).tolist()).encode())
    for name, histogram in zip(dataset['me_names'], dataset['histograms']):
        values = np.ascontiguousarray(histogram[selected.to_numpy()])
        digest.update(f'{name}:{values.shape}:{values.dtype}'.encode())
        digest.update(memoryview(values))
    digest.update(json.dumps(_metadata_hashes(frame.loc[selected]), sort_keys=True).encode())
    return digest.hexdigest()


def sample_selection_rows(frame, role, limit=512, seed=SEED, *, allow_partial_runs=False, pileup=None):
    """Balance runs/eta entries; the PU campaign also retains each populated PU bin."""
    selected = frame.loc[frame.split.eq(role)]
    if role not in ROLES or selected.empty or not selected.quality_pass.all():
        raise ValueError('Complexity selection requires nonempty quality-qualified selection runs')
    if allow_partial_runs:
        if ('run_role' not in frame or frame.groupby('run_number').run_role.nunique().gt(1).any()
                or not selected.run_role.eq(role).all()):
            raise ValueError('Complexity selection requires disjoint saved physical-run roles')
        same_run_test = frame.run_role.ne('test') & frame.split.eq('test')
        if (frame.loc[~same_run_test, 'split'].ne(frame.loc[~same_run_test, 'run_role']).any()
                or frame.loc[same_run_test, 'quality_pass'].any()
                or not frame.loc[same_run_test, 'test_group'].eq('same_run_test').all()
                or frame.loc[same_run_test, 'common_test'].any()):
            raise ValueError('Only failed-quality LS may enter the additional same-run Test')
    else:
        if 'campaign_run_pass' in selected and not selected.campaign_run_pass.all():
            raise ValueError('Complexity selection requires entirely campaign-qualified physical runs')
        if frame.groupby('run_number').split.nunique().gt(1).any():
            raise ValueError('A physical run occurs in more than one role')
    groups = [group.sort_values(['eta_entries', *IDS], kind='stable')
              for _, group in selected.groupby('run_number', sort=True)]
    if limit < len(groups):
        raise ValueError('Selection budget must include every reserved physical run')
    quota = np.zeros(len(groups), dtype=int)
    while quota.sum() < min(limit, len(selected)):
        for i, group in enumerate(groups):
            if quota[i] < len(group):
                quota[i] += 1
            if quota.sum() == min(limit, len(selected)):
                break
    rng, rows = np.random.default_rng(seed), []
    for group, count in zip(groups, quota):
        edges = np.linspace(0, len(group), count+1).astype(int)
        rows.extend(group.index[int(rng.integers(low, high))]
                    for low, high in zip(edges[:-1], edges[1:]))
    if allow_partial_runs:
        from src.dataset.splits import PU_EDGES
        from src.dataset.grouping import recorded_pileup

        pileup = recorded_pileup(selected) if pileup is None else pileup.reindex(selected.index)
        if not np.isfinite(pileup).all() or (pileup < 0).any():
            raise ValueError('PU-covered complexity samples need finite nonnegative recorded-weighted PU')
        bins = pd.Series(np.searchsorted(PU_EDGES[1:-1], pileup, side='right'), index=selected.index)
        base = selected.loc[rows]
        mandatory = []
        for value in sorted(bins.unique()):
            available = base.loc[bins.reindex(base.index).eq(value)]
            if available.empty:
                available = selected.loc[bins.eq(value)].sort_values(['eta_entries', *IDS], kind='stable')
            mandatory.append(int(available.index[len(available)//2]))
        covered_runs = set(selected.loc[mandatory, 'run_number'])
        for run, available in base.groupby('run_number', sort=True):
            if run not in covered_runs:
                mandatory.append(int(available.index[len(available)//2]))
        mandatory = list(dict.fromkeys(mandatory))
        if len(mandatory) > min(limit, len(selected)):
            raise ValueError('Increase the selection budget to retain every physical run and populated PU bin')
        rows = list(dict.fromkeys(mandatory+rows))[:min(limit, len(selected))]
        if (set(selected.loc[rows, 'run_number']) != set(selected.run_number)
                or set(bins.loc[rows]) != set(bins)):
            raise AssertionError('Complexity sampling lost a physical run or populated PU bin')
    return np.asarray(sorted(rows), dtype=np.int64)


def choose_components(validation):
    """Choose the exact minimum; standard errors are plotting diagnostics."""
    records = []
    for me, values in validation.groupby('me', sort=False):
        observations = values.groupby(['K', 'sample_id', 'run_number']).heldout_deviance_per_entry.mean()
        runs = observations.groupby(['K', 'run_number']).mean().unstack('K')
        if runs.isna().any().any() or runs.empty:
            raise ValueError('Every candidate needs the same nonempty evaluation runs')
        means = runs.mean().sort_index()
        best = int(means.idxmin())
        rows = []
        for k in runs.columns:
            rows.append(dict(me=me, K=int(k), heldout_deviance_per_entry=float(means[k]),
                se=float(runs[k].std(ddof=1)/np.sqrt(len(runs))) if len(runs) > 1 else 0.,
                delta_to_best=float(means[k]-means[best]),
                evaluation_runs=len(runs), observations=int(values.loc[values.K.eq(k), 'sample_id'].nunique())))
        for row in rows:
            row.update(chosen=row['K'] == best, best_deviance_K=best,
                       chosen_at_upper_boundary=best == int(max(runs.columns)))
        records.extend(rows)
    return pd.DataFrame(records)


def plot_selection(summary, destination):
    """Overlay all ME curves; stars show the selected complexity."""
    import matplotlib.pyplot as plt
    import mplhep as hep
    from src.plotting.models.scores import ME_LABELS, save

    plt.style.use(hep.style.CMS)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8.5), layout='constrained')
    for me, (name, values) in enumerate(summary.groupby('me', sort=False)):
        values = values.sort_values('K')
        color = plt.get_cmap('tab10')(me)
        label = ME_LABELS.get(name.split('__')[-1], name.split('__')[-1])
        ax.errorbar(values.K, values.heldout_deviance_per_entry, yerr=values.se, fmt='o-',
                    capsize=3, color=color, label=label)
        chosen = values.loc[values.chosen].iloc[0]
        ax.scatter([chosen.K], [chosen.heldout_deviance_per_entry], color=color,
                   marker='*', s=700, zorder=4)
    counts = sorted(summary.K.unique())
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(counts, [str(int(k)) for k in counts])
    ax.set(xlabel='Gaussians', ylabel='Held-out deviance / entry')
    ax.margins(x=.05, y=.08)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, markerscale=1.8)
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None, rlabel='Complexity selection')
    save(fig, destination/'selection.png')
    fig, ax = plt.subplots(figsize=(11, 6.5))
    chosen = summary.loc[summary.chosen]
    ax.barh(range(len(chosen)), chosen.K, color='tab:blue')
    ax.set_yticks(range(len(chosen)), [ME_LABELS.get(name.split('__')[-1], name.split('__')[-1])
                                    for name in chosen.me])
    ax.invert_yaxis()
    ax.set_xlabel('Gaussians')
    for i, k in enumerate(chosen.K):
        ax.text(k, i, f' {int(k)}', va='center')
    ax.set_xlim(0, chosen.K.max()*1.2)
    fig.tight_layout()
    save(fig, destination/'components.png')


def select_components(dataset, output, plot_output, *, max_observations=512,
                      repeats=3, seed=SEED, settings=None):
    """Select Gaussian capacity for per-observation fits on reserved runs.

    Each candidate reference is the equal-observation average of normalized
    complexity_fit histograms. It only initializes independent free fits to
    80% of each complexity_evaluate observation's bin counts. The other 20%
    score those fits; three fixed count splits are shared across all K. Thus
    evaluation counts never enter the reference, nor score their own fit.
    AE Train, Validation and Test are not used. K is selected on 1 pb^-1 groups
    and shared with the native-LS mode. Every ME evaluates all five K values;
    the exact minimum equal-run held-out deviance selects its Gaussian count.
    """
    import torch

    if repeats < 1:
        raise ValueError('Expected positive count-split repeats')
    if dataset.get('ls_grouping', {}).get('min_recorded_lumi_pb') != 1.:
        raise ValueError('Choose shared Gaussian counts on 1 pb^-1 groups')
    settings = dict(SETTINGS if settings is None else settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = dataset['frame']
    if dataset.get('split_policy') != SPLIT_POLICY:
        raise ValueError('Complexity selection requires the active physical-run split policy')
    from src.dataset.grouping import recorded_pileup

    pileup = recorded_pileup(frame.loc[frame.split.isin(ROLES)])
    rows = {role: sample_selection_rows(frame, role, max_observations, seed,
                                       allow_partial_runs=True, pileup=pileup) for role in ROLES}
    tables, counts = [], {}
    extra = [name for name in ('ls_end', 'n_ls') if name in frame]
    for role in ROLES:
        table = frame.loc[rows[role], [*IDS, 'split', 'era', 'eta_entries', *extra]].copy()
        table['pileup_recorded_weighted'] = pileup.reindex(table.index).to_numpy()
        table.insert(0, 'sample_id', np.arange(len(table)))
        table.insert(1, 'dataset_row', rows[role])
        tables.append(table)
        counts[role] = [np.asarray(histogram[rows[role]], dtype=np.float64)
                        for histogram in dataset['histograms']]
        if any(not np.isfinite(value).all() or (value < 0).any() for value in counts[role]):
            raise ValueError('Expected finite nonnegative native-bin selection histograms')
    observations = pd.concat(tables, ignore_index=True)
    if any(not np.array_equal(value, value.astype(np.int64))
           for value in counts['complexity_evaluate']):
        raise ValueError('Count-held-out evaluation requires integer native-bin contents')
    rng = np.random.default_rng(seed)
    folds = [[rng.binomial(value.astype(np.int64), .8) for value in counts['complexity_evaluate']]
             for _ in range(repeats)]
    digest = hashlib.sha256(observations.to_csv(index=False).encode())
    digest.update(json.dumps(dataset['axes'], sort_keys=True, default=lambda v: np.asarray(v).tolist()).encode())
    for role in ROLES:
        for name, value in zip(dataset['me_names'], counts[role]):
            digest.update(f'{role}:{name}'.encode())
            digest.update(np.ascontiguousarray(value, dtype='<f8').tobytes())
    run_split = dataset['run_split']
    controls = {key: settings[key] for key in ('basis_iterations', 'reference_iterations', 'scale_floor_bins',
        'weight_iterations', 'prefit_iterations', 'prefit_lr', 'prefit_batch_size',
        'prefit_device', 'prefit_tolerance', 'max_scale')}
    controls['component_element_budget'] = MAX_COMPONENT_ELEMENTS
    identity = dict(version='full-grid-per-observation-count-holdout-minimum-v2', campaign=dataset.get('campaign'),
        data_fingerprint=digest.hexdigest(),
        selection_source_sha256=dataset.get('selection_source_sha256') or selection_source_fingerprint(dataset),
        metadata_sha256=_metadata_hashes(frame.loc[frame.split.isin(ROLES)]),
        me_names=list(dataset['me_names']), seed=int(seed), max_observations_per_role=int(max_observations),
        complexity_fit_runs=sorted(int(run) for run in run_split['complexity_fit']),
        complexity_evaluate_runs=sorted(int(run) for run in run_split['complexity_evaluate']),
        controls=controls, candidates=list(CANDIDATES),
        count_split_repeats=int(repeats), fitting_fraction=.8,
        ls_grouping=dataset['ls_grouping'], metric='heldout_deviance_per_entry',
        reference_normalization='equal weight per nonempty normalized complexity_fit observation',
        evaluation='FIT-only reference initializes free fits on 80% of each independent EVALUATE observation; score the withheld 20%',
        selection_rule=SELECTION_RULE)
    identity.update(split_policy=SPLIT_POLICY, pu_coverage=dataset['pu_coverage'],
                    sampling_policy=PU_SAMPLING_POLICY)
    manifest_path = output/'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        changed = {key for key, value in identity.items() if manifest.get(key) != value}
        # Validation/Test policy does not alter the reserved complexity data.
        # Reuse only when their actual observations, counts and controls match.
        metadata_only = changed <= {'split_policy', 'pu_coverage'}
        if changed and not metadata_only:
            raise ValueError('Stored complexity selection differs from the reserved data/settings')
        if manifest.get('completed'):
            summary = pd.read_csv(output/'summary.csv')
            if (len(summary) != len(dataset['me_names'])*len(CANDIDATES)
                    or any(values.K.tolist() != list(CANDIDATES) for _, values in summary.groupby('me'))):
                raise ValueError('Completed selection does not contain the full candidate grid')
            if summary.loc[summary.chosen].K.astype(int).tolist() != manifest['components']:
                raise ValueError('Complexity selection table and manifest disagree')
            if hashlib.sha256((output/'references.pt').read_bytes()).hexdigest() != manifest['references_sha256']:
                raise ValueError('Cached complexity references differ from the completed manifest')
            if hashlib.sha256((output/'evaluation_fitting_counts.npz').read_bytes()).hexdigest() != manifest['count_folds_sha256']:
                raise ValueError('Cached evaluation count folds differ from the completed manifest')
            if changed:
                manifest.update(identity)
                manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
            plot_selection(summary, plot_output)
            print(f'Compatible complexity selection reused: {manifest_path}', flush=True)
            return manifest
    else:
        observations.to_csv(output/'observations.csv', index=False)
        np.savez_compressed(output/'counts.npz', **{f'{role}_me_{me}': value
            for role in ROLES for me, value in enumerate(counts[role])})
        np.savez_compressed(output/'evaluation_fitting_counts.npz', **{
            f'repeat_{repeat}_me_{me}': value
            for repeat, fold in enumerate(folds) for me, value in enumerate(fold)})
        manifest_path.write_text(json.dumps(dict(identity, completed=False), indent=2)+'\n')
    with np.load(output/'evaluation_fitting_counts.npz') as cache:
        for repeat, fold in enumerate(folds):
            for me, value in enumerate(fold):
                if not np.array_equal(cache[f'repeat_{repeat}_me_{me}'], value):
                    raise ValueError('Cached count folds differ from the recorded seed/data')

    validation_path, references_path = output/'validation.csv', output/'references.pt'
    validation = pd.read_csv(validation_path) if validation_path.is_file() else pd.DataFrame()
    references = torch.load(references_path, weights_only=False) if references_path.is_file() else {}
    timing_path = output/'timing.csv'
    timing = pd.read_csv(timing_path).to_dict('records') if timing_path.is_file() else []
    evaluate = observations.loc[observations.split.eq('complexity_evaluate')].reset_index(drop=True)
    for me, (name, axis) in enumerate(zip(dataset['me_names'], dataset['axes'])):
        fit, evaluated = counts['complexity_fit'][me], counts['complexity_evaluate'][me]
        fit_n = fit.sum(1)
        fit_valid = fit_n > 0
        valid_pairs = {(repeat, int(i)) for repeat, fold in enumerate(folds)
                       for i in np.flatnonzero((fold[me].sum(1) > 0) & ((evaluated-fold[me]).sum(1) > 0))}
        if not fit_valid.any() or not valid_pairs:
            raise ValueError(f'No nonempty FIT/EVALUATE observations for {name}')
        pooled = (fit[fit_valid]/fit_n[fit_valid, None]).sum(0)
        for k in CANDIDATES:
            values = (validation.loc[validation.me.eq(name) & validation.K.eq(k)]
                      if not validation.empty else pd.DataFrame())
            key = f'{me}:{k}'
            if values.empty:
                started = perf_counter()
                basis = fit_reference(pooled, axis, components=k,
                    iterations=controls['basis_iterations'], reference_iterations=controls['reference_iterations'],
                    scale_floor_bins=controls['scale_floor_bins'])
                reference_seconds = perf_counter()-started
                parts, stability, batches = [], [], []
                for repeat, fold in enumerate(folds):
                    fitting = fold[me]
                    heldout = evaluated-fitting
                    fitting_n, heldout_n = fitting.sum(1), heldout.sum(1)
                    valid = (fitting_n > 0) & (heldout_n > 0)
                    if not valid.any():
                        continue
                    result = prefit_free([fitting[valid]], [basis], settings)
                    probability = decode_free(result['features'], [basis], settings['max_scale'])[0]
                    losses = deviance(heldout[valid], probability)
                    fitting_losses = deviance(fitting[valid], probability)
                    part = evaluate.loc[valid, ['sample_id', 'run_number']].copy()
                    part.insert(0, 'repeat', repeat)
                    part.insert(0, 'K', k)
                    part.insert(0, 'me', name)
                    part['fitting_entries'], part['heldout_entries'] = fitting_n[valid], heldout_n[valid]
                    part['heldout_deviance'] = losses
                    part['heldout_deviance_per_entry'] = losses/heldout_n[valid]
                    part['fitting_deviance_per_entry'] = fitting_losses/fitting_n[valid]
                    parts.append(part)
                    stability.append(result['diagnostics'][0]['final_step_stable_fraction'])
                    batches.append(result['diagnostics'][0]['batch_size'])
                values = pd.concat(parts, ignore_index=True)
                references[key] = basis
                torch.save(references, references_path)
                validation = pd.concat([validation, values], ignore_index=True)
                validation.to_csv(validation_path, index=False)
                timing.append(dict(me=name, K=k, free_parameters=3*k-1, native_bins=evaluated.shape[1],
                    fit_observations=int(fit_valid.sum()), evaluation_pairs=len(valid_pairs),
                    reference_seconds=reference_seconds, seconds=perf_counter()-started,
                    effective_prefit_batch_size=int(min(batches)),
                    final_step_stable_fraction=float(np.mean(stability)), **controls))
                pd.DataFrame(timing).to_csv(timing_path, index=False)
            elif (key not in references or len(values) != len(valid_pairs)
                  or set(zip(values['repeat'], values.sample_id)) != valid_pairs):
                raise ValueError(f'Incomplete cached candidate: {name}, K={k}')
            observation_scores = values.groupby(['sample_id', 'run_number']).heldout_deviance_per_entry.mean()
            mean = float(observation_scores.groupby('run_number').mean().mean())
            print(f'Complexity {name}: K={k}, held-out deviance/entry={mean:.6g}', flush=True)
    summary = choose_components(validation)
    if (len(summary) != len(dataset['me_names'])*len(CANDIDATES)
            or any(values.K.tolist() != list(CANDIDATES) for _, values in summary.groupby('me'))):
        raise ValueError('Every ME must complete the entire candidate grid')
    summary.to_csv(output/'summary.csv', index=False)
    selected = summary.loc[summary.chosen]
    manifest = dict(identity, completed=True, components=selected.K.astype(int).tolist(),
        tested_components={name: sorted(int(k) for k in values.K.unique())
                           for name, values in validation.groupby('me', sort=False)},
        sampled_runs={role: sorted(int(run) for run in observations.loc[observations.split.eq(role), 'run_number'].unique())
                      for role in ROLES},
        source_observations={role: int(frame.split.eq(role).sum()) for role in ROLES},
        sampled_observations={role: int(len(rows[role])) for role in ROLES},
        references_sha256=hashlib.sha256(references_path.read_bytes()).hexdigest(),
        count_folds_sha256=hashlib.sha256((output/'evaluation_fitting_counts.npz').read_bytes()).hexdigest(),
        finite_budget='Recorded EM/L-BFGS reference and per-observation Adam iteration budgets; global convergence is not guaranteed')
    temporary = manifest_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, indent=2)+'\n')
    temporary.replace(manifest_path)
    plot_selection(summary, plot_output)
    print(f'Selected Gaussian counts: {manifest["components"]}', flush=True)
    return manifest


def main():
    import torch
    from src.dataset.build import load_dataset_for_mode

    parser = argparse.ArgumentParser(
        description='Scan K=2, 4, 8, 16, 32 per ME and select minimum held-out deviance.')
    parser.add_argument('--data', default=DIALS)
    parser.add_argument('--campaign', choices=CAMPAIGNS, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = load_dataset_for_mode('ls_group_1pb', root=args.data,
                                    years=(2024, 2025, 2026), campaign=args.campaign)
    select_components(dataset, PREFIT_OUT / 'complexity', PLOTS_MODEL_OUT / 'complexity')


if __name__ == '__main__':
    main()
