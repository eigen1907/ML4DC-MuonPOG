"""Sum consecutive quality-compatible LS to a recorded-luminosity target."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.models.config import IDS
from scripts.models.preprocessing import _moments


def grouping_scope(policy):
    if not policy:
        return 'ls_no_group'
    if policy.get('version') != 'recorded-luminosity-quality-v2':
        raise ValueError('Unknown LS grouping policy')
    return f'ls_group_{policy["min_recorded_lumi_pb"]:g}pb'


def replay_grouping(dataset, policy):
    """Reproduce a checkpoint's grouping and its exact boundary definition."""
    if not policy:
        return dataset
    grouping_scope(policy)
    result = group_lumisections(dataset, min_recorded_lumi=policy['min_recorded_lumi_pb'])
    if result['ls_grouping'] != policy:
        raise ValueError('LS grouping policy differs from the checkpoint')
    return result


def _recorded_luminosity(frame):
    """Join cached OMS recorded luminosity in pb^-1 to original (run, LS)."""
    years = frame.dataset.str.extract(r'/Run(20\d\d)')[0]
    if years.isna().any():
        raise ValueError('Cannot determine OMS years from dataset names')
    keys, field, tables = ['run_number', 'ls_number'], 'recorded_lumi_per_lumisection', []
    for year in sorted(years.unique()):
        payload = json.loads((Path('data/oms')/f'{year}.json').read_text())
        table = pd.DataFrame(payload['lumisections']).rename(columns={'lumisection_number': 'ls_number'})
        tables.append(table[keys+[field]])
    matched = frame[keys].merge(pd.concat(tables, ignore_index=True), on=keys,
                                how='left', validate='many_to_one', sort=False)
    values = matched[field].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Every grouped LS needs finite nonnegative OMS recorded luminosity')
    return values


def recorded_pileup(frame):
    """Recorded-luminosity-weighted PU for every group, without per-group joins."""
    tables = []
    for year in sorted(frame.era.str[:4].unique()):
        rows = json.loads((Path('data/oms')/f'{year}.json').read_text())['lumisections']
        tables.append(pd.DataFrame(rows)[['run_number', 'lumisection_number',
                                         'pileup', 'recorded_lumi_per_lumisection']])
    table = pd.concat(tables).set_index(['run_number', 'lumisection_number'])
    if table.index.duplicated().any():
        raise ValueError('Duplicate OMS run/LS records')
    counts = frame.n_ls.to_numpy(int)
    if not np.array_equal(frame.ls_end-frame.ls_number+1, counts):
        raise ValueError('Expected consecutive LS inside each observation')
    groups = np.repeat(np.arange(len(frame)), counts)
    offsets = np.arange(counts.sum())-np.repeat(np.cumsum(counts)-counts, counts)
    keys = pd.MultiIndex.from_arrays([np.repeat(frame.run_number, counts),
                                     np.repeat(frame.ls_number, counts)+offsets])
    matched = table.reindex(keys)
    lumi = matched.recorded_lumi_per_lumisection.to_numpy(float)
    pu = matched.pileup.to_numpy(float)
    if not np.isfinite(lumi).all() or (lumi < 0).any():
        raise ValueError('Missing OMS recorded luminosity inside a group')
    np.testing.assert_allclose(np.bincount(groups, weights=lumi), frame.recorded_lumi_pb,
                               rtol=1e-10, atol=1e-12)
    weights = np.where(np.isfinite(pu), lumi, 0)
    denominator = np.bincount(groups, weights=weights)
    numerator = np.bincount(groups, weights=np.where(np.isfinite(pu), pu, 0)*weights)
    return pd.Series(np.divide(numerator, denominator, out=np.full(len(frame), np.nan),
                               where=denominator > 0), index=frame.index)


def group_lumisections(dataset, *, min_recorded_lumi=1.):
    """Sum whole LS without crossing run, role, native quality changes or gaps.

    Short tails join the preceding complete group within the same segment.
    Entire segments below the luminosity target are counted and omitted.
    """
    from scripts.data.dials import CAMPAIGN_FLAGS, validation_roles

    if (isinstance(min_recorded_lumi, bool) or not np.isfinite(min_recorded_lumi)
            or min_recorded_lumi <= 0 or dataset.get('ls_grouping')):
        raise ValueError('Expected an ungrouped dataset and a positive luminosity target')
    original = dataset['frame']
    if (original.empty or original.duplicated(IDS).any() or not original.eta_entries.gt(0).all()
            or not np.array_equal(original.index, np.arange(len(original)))):
        raise ValueError('Expected unique positive-eta LS and a consecutive frame index')
    order = original.sort_values(IDS, kind='stable').index.to_numpy()
    frame = original.iloc[order].reset_index(drop=True)
    measure = _recorded_luminosity(frame)
    frame['recorded_lumi_pb'] = measure
    status_columns = sorted(name for name in frame if name.startswith('rr_') and name.endswith('_status'))
    keys = ['dataset', 'run_number', 'split', 'dcs_pass', 'muon_json_pass',
            'golden_json_pass', *[f'{prefix}_pass' for prefix in CAMPAIGN_FLAGS.values()],
            *status_columns]
    boundaries = frame[keys].ne(frame[keys].shift()).any(axis=1) | frame.ls_number.diff().ne(1)
    segments = np.flatnonzero(boundaries)
    target = float(min_recorded_lumi)
    threshold = target*(1-1e-12)
    partitions, keep, appended = [], [], 0
    for begin, end in zip(segments, np.r_[segments[1:], len(frame)]):
        first, luminosity, completed = begin, 0., len(partitions)
        for row in range(begin, end):
            luminosity += measure[row]
            if luminosity >= threshold:
                partitions.append([first, row+1])
                keep.append(True)
                first, luminosity = row+1, 0.
        if first < end:
            if len(partitions) > completed:
                partitions[-1][1] = end
                appended += 1
            else:
                partitions.append([begin, end])
                keep.append(False)
    bounds, keep = np.asarray(partitions, dtype=np.int64), np.asarray(keep, dtype=bool)
    if not keep.any():
        raise ValueError('No contiguous quality-compatible LS segment reaches the luminosity target')
    first, last = bounds[keep].T
    sizes = last-first
    grouped = frame.iloc[first].copy().reset_index(drop=True)
    grouped['ls_end'] = frame.ls_number.to_numpy()[last-1]
    grouped['n_ls'] = sizes
    grouped['recorded_lumi_pb'] = np.add.reduceat(measure, bounds[:, 0])[keep]

    def sums(values):
        values = np.asarray(values)
        if len(values) != len(frame):
            raise ValueError('Histogram and metadata row counts differ')
        return np.add.reduceat(values[order], bounds[:, 0], axis=0, dtype=np.int64)[keep]

    histograms = [sums(values) for values in dataset['histograms']]
    for name in ('eta_entries', 'phi_entries'):
        if name in original:
            grouped[name] = sums(original[name].to_numpy())
    if not grouped.recorded_lumi_pb.ge(threshold).all():
        raise AssertionError('An incomplete luminosity group survived')

    def coverage(values):
        result = {}
        for value in values.unique():
            selected = values.eq(value).to_numpy()[first]
            retained = int(sizes[selected].sum())
            count = int(values.eq(value).sum())
            result[str(value)] = dict(original_ls=count, retained_ls=retained,
                                      groups=int(selected.sum()), excluded_ls=count-retained)
        return result

    result = dict(dataset)
    result.pop('_shape_cache', None)
    roles = dataset.get('validation_roles')
    if roles is None:
        roles = (validation_roles(frame, quality_split=True, policy=dataset.get('split_policy'))
                 if frame.split.eq('validation').any() else dict(monitor_runs=[], calibration_runs=[]))
    policy = dict(version='recorded-luminosity-quality-v2', min_recorded_lumi_pb=target,
                  source_field='recorded_lumi_per_lumisection', boundaries=keys,
                  tail='append_previous', short_segments='exclude')
    result.update(frame=grouped, histograms=histograms,
        totals=np.column_stack([values.sum(1, dtype=np.int64) for values in histograms]),
        root_entries=sums(dataset['root_entries']),
        features=np.column_stack([_moments(values, axis['low'], axis['high'])
                                  for values, axis in zip(histograms, dataset['axes'])]),
        validation_roles=roles, ls_grouping=policy,
        grouping_summary=dict(original_ls=len(frame), retained_ls=int(sizes.sum()),
            groups=len(grouped), excluded_ls=int(len(frame)-sizes.sum()),
            excluded_segments=int((~keep).sum()), appended_tail_segments=appended,
            by_split=coverage(frame.split), by_quality=coverage(frame.label)))
    print(f'Grouped {len(frame):,} LS into {len(grouped):,} observations '
          f'(recorded luminosity >= {target:g} pb^-1); '
          f'excluded {result["grouping_summary"]["excluded_ls"]:,} LS in incomplete segments', flush=True)
    return result
