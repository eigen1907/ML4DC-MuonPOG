"""Physical-run splitting, PU diagnostics, validation roles, and dataset fingerprinting."""

import hashlib
import json

import numpy as np
import pandas as pd

from src.config import CAMPAIGNS, DATASET_OUT, DEFAULT_CAMPAIGN, IDS, SEED, SPLIT_POLICY
from src.dataset.loader import (
    CAMPAIGN_FLAGS, MUON6_STATUS_COLUMNS, RR_ALL_COMPONENTS, quality_sources,
)
from src.dataset.metadata_io import load_oms_ls, oms_ls_path, oms_ls_sha256


PU_EDGES = (0., 10., 20., 40., 60., np.inf)
PU_BIN_LABELS = ('PU < 10', '10 <= PU < 20', '20 <= PU < 40', '40 <= PU < 60', 'PU >= 60')
PU_PROFILE_COLUMNS = ('pu_lumi_0_10', 'pu_lumi_10_20', 'pu_lumi_20_40',
                      'pu_lumi_40_60', 'pu_lumi_60_inf')
PU_GROUP_LUMI_COLUMNS = tuple(name.replace('pu_lumi_', 'pu_group_lumi_') for name in PU_PROFILE_COLUMNS)
PU_GROUP_COUNT_COLUMNS = tuple(name.replace('pu_lumi_', 'pu_groups_') for name in PU_PROFILE_COLUMNS)


def matching_cached_rows(cached, current, *, campaign=None):
    """Require frozen inference to reproduce every native quality/split column."""
    return (set(current).issubset(cached)
            and cached[list(current)].reset_index(drop=True).equals(current.reset_index(drop=True)))


def _pu_run_profiles(frame):
    """Summarize qualified LS using OMS luminosity, never histogram shapes or scores."""
    years = sorted(int(year) for year in frame.era.str[:4].unique())
    sources = oms_ls_sha256(years)
    oms = load_oms_ls(years)[['run_number', 'ls_number', 'pileup', 'recorded_lumi']].rename(
        columns={'recorded_lumi': 'lumi'})
    if oms.duplicated(['run_number', 'ls_number']).any():
        raise ValueError('Duplicate OMS run/LS records in PU allocation')
    status_columns = sorted(name for name in frame if name.startswith('rr_') and name.endswith('_status'))
    keys = ['dataset', 'run_number', 'dcs_pass', 'muon_json_pass', 'golden_json_pass',
            *[f'{prefix}_pass' for prefix in CAMPAIGN_FLAGS.values()], *status_columns]
    good = frame.loc[frame.quality_pass, [*keys, 'ls_number']].merge(
        oms, on=['run_number', 'ls_number'], how='left', validate='one_to_one')
    if (not np.isfinite(good[['pileup', 'lumi']]).all().all()
            or (good[['pileup', 'lumi']] < 0).any().any()):
        raise ValueError('Qualified LS need finite nonnegative OMS pile-up and recorded luminosity')
    good['pu_bin'] = np.searchsorted(PU_EDGES[1:-1], good.pileup, side='right')
    profiles = frame.groupby('run_number', sort=True).agg(
        era=('era', 'first'), mandatory_bad_run=('rr_bad_run', 'any'))
    profiles['year'] = profiles.era.str[:4]
    profiles['good_ls'] = good.groupby('run_number').size().reindex(profiles.index, fill_value=0)
    mass = good.groupby(['run_number', 'pu_bin']).lumi.sum().unstack(fill_value=0)
    for i, name in enumerate(PU_PROFILE_COLUMNS):
        profiles[name] = mass.get(i, pd.Series(dtype=float)).reindex(profiles.index, fill_value=0)
    # Metadata-only 1 pb groups identify conditions that survive grouping. No ME
    # contents enter this profile, and the resulting run roles are shared by modes.
    good = good.sort_values(IDS, kind='stable').reset_index(drop=True)
    boundaries = good[keys].ne(good[keys].shift()).any(axis=1) | good.ls_number.diff().ne(1)
    segments = np.flatnonzero(boundaries)
    luminosity = good.lumi.to_numpy(float)
    partitions = []
    for begin, end in zip(segments, np.r_[segments[1:], len(good)]):
        first, accumulated, completed = begin, 0., len(partitions)
        for row in range(begin, end):
            accumulated += luminosity[row]
            if accumulated >= 1-1e-12:
                partitions.append([first, row+1])
                first, accumulated = row+1, 0.
        if first < end and len(partitions) > completed:
            partitions[-1][1] = end
    if not partitions:
        raise ValueError('No qualified metadata segments reach 1 pb for PU allocation')
    first, stop = np.asarray(partitions).T
    cumulative = np.r_[0., luminosity.cumsum()]
    weighted = np.r_[0., (luminosity*good.pileup.to_numpy(float)).cumsum()]
    group_lumi = cumulative[stop]-cumulative[first]
    grouped = pd.DataFrame({'run_number': good.run_number.iloc[first].to_numpy(),
        'lumi': group_lumi, 'pu_bin': np.searchsorted(PU_EDGES[1:-1],
            (weighted[stop]-weighted[first])/group_lumi, side='right')})
    grouped_mass = grouped.groupby(['run_number', 'pu_bin']).lumi.sum().unstack(fill_value=0)
    grouped_count = grouped.groupby(['run_number', 'pu_bin']).size().unstack(fill_value=0)
    for i, (mass_name, count_name) in enumerate(zip(PU_GROUP_LUMI_COLUMNS, PU_GROUP_COUNT_COLUMNS)):
        profiles[mass_name] = grouped_mass.get(i, pd.Series(dtype=float)).reindex(profiles.index, fill_value=0)
        profiles[count_name] = grouped_count.get(i, pd.Series(dtype=int)).reindex(profiles.index, fill_value=0)
    profiles['good_recorded_lumi_pb'] = profiles[list(PU_PROFILE_COLUMNS)].sum(axis=1)
    fail_mask = frame.rr_dcs_pass & ~frame.rr_muon6_pass & frame.eta_entries.gt(0)
    muon6_fail_runs = set()
    if fail_mask.any():
        failed = frame.loc[fail_mask, [*keys, 'ls_number']].merge(
            oms, on=['run_number', 'ls_number'], how='left', validate='one_to_one')
        if not np.isfinite(failed['lumi']).all() or (failed['lumi'] < 0).any():
            raise ValueError('Muon-6 Fail LS need finite nonnegative OMS recorded luminosity')
        failed = failed.sort_values(IDS, kind='stable').reset_index(drop=True)
        fail_bounds = failed[keys].ne(failed[keys].shift()).any(axis=1) | failed.ls_number.diff().ne(1)
        fail_segs = np.flatnonzero(fail_bounds)
        fail_lumi = failed.lumi.to_numpy(float)
        fail_runs = failed.run_number.to_numpy(int)
        for begin, end in zip(fail_segs, np.r_[fail_segs[1:], len(failed)]):
            if fail_lumi[begin:end].sum() >= 1-1e-12:
                muon6_fail_runs.add(int(fail_runs[begin]))
    profiles['mandatory_muon6_fail_run'] = profiles.index.isin(muon6_fail_runs)
    profiles['mandatory_test_run'] = profiles.mandatory_bad_run | profiles.mandatory_muon6_fail_run
    profiles['eligible'] = profiles.good_ls.gt(0) & ~profiles.mandatory_test_run
    return profiles.reset_index(), sources


def _partition_random_runs(profiles, fractions=None):
    """Randomly partition eligible physical runs into disjoint roles (no PU balancing)."""
    fractions = fractions or dict(complexity_fit=.16, complexity_evaluate=.04,
                                  train=.40, validation=.20, test=.20)
    names = tuple(fractions)
    weights = np.asarray(list(fractions.values()), dtype=float)
    if not np.isclose(weights.sum(), 1):
        raise ValueError('Role fractions must sum to one')
    eligible = profiles.loc[profiles.eligible].sort_values('run_number').reset_index(drop=True)
    if eligible.empty:
        raise ValueError('Random run split needs quality-qualified eligible runs')
    target = len(eligible)*weights
    counts = np.floor(target).astype(int)
    counts[np.argsort(-(target-counts), kind='stable')[:len(eligible)-counts.sum()]] += 1
    rng = np.random.default_rng(SEED)
    shuffled = eligible.run_number.to_numpy(dtype=int)[rng.permutation(len(eligible))]
    roles, offset = {}, 0
    for name, count in zip(names, counts):
        roles[name] = set(int(run) for run in shuffled[offset:offset+int(count)])
        offset += int(count)
    return roles


def _assign_quality_splits(frame, run_split=None, *, policy=SPLIT_POLICY,
                           campaign=DEFAULT_CAMPAIGN):
    """Freeze a shared physical-run holdout, then allocate qualified LS."""
    if policy != SPLIT_POLICY or campaign not in CAMPAIGNS:
        raise ValueError('Unknown quality campaign or split policy')
    frame = frame.copy().drop(columns='validation_role', errors='ignore')
    if frame.groupby('run_number').dataset.nunique().gt(1).any():
        raise ValueError('Choose one processing per physical run before assigning roles')
    observed = set(frame.run_number)
    profiles = {}
    for name, prefix in CAMPAIGN_FLAGS.items():
        candidate = frame.assign(
            quality_pass=frame[f'{prefix}_pass'] & frame.rr_muon6_pass & frame.eta_entries.gt(0))
        profiles[name], sources = _pu_run_profiles(candidate)
    baseline_roles = _partition_random_runs(profiles[DEFAULT_CAMPAIGN])
    broad_eligible = set(profiles[DEFAULT_CAMPAIGN].loc[profiles[DEFAULT_CAMPAIGN].eligible, 'run_number'])
    common = baseline_roles['test'] | (observed-broad_eligible)
    profile = profiles[campaign]
    eligible = set(profile.loc[profile.eligible, 'run_number'])
    if run_split is not None:
        roles = {name: set(members) for name, members in run_split.items()}
    elif campaign == DEFAULT_CAMPAIGN:
        roles = baseline_roles
        roles['test'] = common
    else:
        developing = profile.loc[profile.eligible & ~profile.run_number.isin(common)]
        roles = _partition_random_runs(developing,
            dict(complexity_fit=.20, complexity_evaluate=.05, train=.50, validation=.25))
        roles['test'] = observed-set().union(*roles.values())
    names = ('complexity_fit', 'complexity_evaluate', 'train', 'validation', 'test')
    if (set(roles) != set(names) or set().union(*roles.values()) != observed
            or any(roles[a] & roles[b] for i, a in enumerate(names) for b in names[i+1:])
            or set().union(*(roles[name] for name in names[:-1]))-eligible
            or not common.issubset(roles['test'])):
        raise ValueError('Run roles must be disjoint and preserve the shared blind Test')
    mandatory_bad = set(profile.loc[profile.mandatory_bad_run, 'run_number'])
    mandatory_muon6 = set(profile.loc[profile.mandatory_muon6_fail_run, 'run_number'])
    if not (mandatory_bad | mandatory_muon6).issubset(roles['test']):
        raise ValueError('Every RR-Muon Bad or >=1 pb^-1 Muon-6 Fail physical run must remain entirely in Test')
    membership = {run: name for name, members in roles.items() for run in members}
    prefix = CAMPAIGN_FLAGS[campaign]
    frame['campaign_pass'] = frame[f'{prefix}_pass']
    frame['campaign_run_pass'] = frame[f'{prefix}_run_pass']
    frame['quality_pass'] = frame.campaign_pass & frame.rr_muon6_pass & frame.eta_entries.gt(0)
    frame['run_role'] = frame.run_number.map(membership)
    frame['split'] = frame.run_role
    same_run_test = frame.run_role.ne('test') & ~frame.quality_pass
    frame.loc[same_run_test, 'split'] = 'test'
    frame['common_test'] = frame.run_role.eq('test') & frame.run_number.isin(common)
    frame['test_group'] = np.where(frame.split.eq('test'),
        np.where(frame.common_test, 'common_test', 'additional_test'), '')
    frame.loc[same_run_test, 'test_group'] = 'same_run_test'
    roles = {name: sorted(int(run) for run in roles[name]) for name in names}
    profile = profile.assign(role=profile.run_number.map(membership),
                             common_test=profile.run_number.isin(common))
    destination = DATASET_OUT / 'pu_coverage'
    destination.mkdir(parents=True, exist_ok=True)
    text = profile.to_csv(index=False)
    (destination / 'run_profiles.csv').write_text(text)
    provenance = dict(policy=SPLIT_POLICY, campaign=campaign, seed=SEED,
        pu_edges=[0, 10, 20, 40, 60, None], fractions=dict(zip(names, (.16, .04, .40, .20, .20))),
        selection=(f'LS-level {prefix} + Muon-6 (L1T, L1T Muon, DT, RPC, GEM, CSC) GOOD; '
                   f'every RR-Muon Bad or >=1 pb^-1 Muon-6 Fail run is mandatory Test'),
        muon6_status_columns=list(MUON6_STATUS_COLUMNS),
        mandatory_muon6_fail_runs=sorted(int(run) for run in mandatory_muon6),
        rr_all_components=list(RR_ALL_COMPONENTS),
        allocation='Uniform random physical-run split of clean Muon-6-GOOD runs (no PU balancing); every RR-Muon Bad or >=1 pb^-1 Muon-6 Fail run is mandatory Test',
        failed_ls='Failed-quality development LS (including <1 pb^-1 Muon-6 Fail fragments) enter same_run_test, outside the independent run holdout',
        common_test_runs=sorted(int(run) for run in common),
        oms_sha256=sources, run_profiles_sha256=hashlib.sha256(text.encode()).hexdigest(),
        validation='All qualified Validation observations monitor training and calibrate the threshold',
        pu_group_runs_available={label: int(profile.loc[profile.eligible, column].gt(0).sum())
                                 for label, column in zip(PU_BIN_LABELS, PU_GROUP_COUNT_COLUMNS)})
    (destination / 'metadata.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return frame, roles, provenance


def assign_quality_splits(frame, run_split=None, *, policy=SPLIT_POLICY, campaign=DEFAULT_CAMPAIGN):
    frame, roles, _ = _assign_quality_splits(frame, run_split, policy=policy, campaign=campaign)
    return frame, roles


def apply_quality_splits(dataset, run_split=None, *, policy=SPLIT_POLICY, campaign=None):
    """Preserve run roles while retaining failed-quality LS in additional Test."""
    campaign = campaign or dataset.get('campaign', DEFAULT_CAMPAIGN)
    frame, roles, provenance = _assign_quality_splits(dataset['frame'], run_split,
                                                      policy=policy, campaign=campaign)
    result = dict(dataset, frame=frame, run_split=roles, split_policy=policy,
                  campaign=campaign, pu_coverage=provenance,
                  common_test_runs=provenance['common_test_runs'])
    result.pop('validation_roles', None)
    return result


def validation_roles(frame, *, quality_split=False, policy=None):
    """Use the same complete Validation set for epoch checks and the threshold."""
    runs = sorted(int(run) for run in frame.loc[frame.split.eq('validation'), 'run_number'].unique())
    if not runs:
        raise ValueError('Validation needs at least one physical run')
    return dict(monitor_runs=runs, calibration_runs=runs.copy())


def fingerprint(dataset):
    """Identify native quality snapshots, run roles, grouping and actual model observations."""
    frame = dataset['frame']
    years = sorted(int(year) for year in frame.dataset.str.extract(r'/Run(20\d\d)')[0].astype(int).unique())
    digest = hashlib.sha256()
    digest.update(json.dumps(quality_sources(years), sort_keys=True).encode())
    digest.update(json.dumps(dict(campaign=dataset.get('campaign'),
        run_split=dataset.get('run_split'), split_policy=dataset.get('split_policy'),
        grouping=dataset.get('ls_grouping'), me_names=dataset['me_names']), sort_keys=True).encode())
    digest.update(json.dumps(dataset['pu_coverage'], sort_keys=True).encode())
    columns = IDS + ['era', 'split', 'label', 'eta_entries']
    columns += [name for name in frame if name.startswith('rr_') or name in
        ('dcs_pass', 'muon_json_pass', 'golden_json_pass', 'rr_all_pass', 'campaign_pass', 'campaign_run_pass', 'quality_pass',
         'common_test', 'test_group',
         'ls_end', 'n_ls', 'recorded_lumi_pb')]
    columns += ['run_role']
    columns += [f'{prefix}_{suffix}' for prefix in CAMPAIGN_FLAGS.values()
                for suffix in ('pass', 'run_pass') if f'{prefix}_{suffix}' in frame]
    columns = list(dict.fromkeys(columns))
    digest.update(frame[columns].to_csv(index=False).encode())
    if dataset.get('ls_grouping'):
        for year in years:
            path = oms_ls_path(year)
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    for hist in dataset['histograms']:
        digest.update(memoryview(np.ascontiguousarray(hist)))
    return digest.hexdigest()
