"""Join cached native Muon histograms to quality masks and split physical runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import (CAMPAIGNS, DATASET_OUT, DEFAULT_CAMPAIGN, DCS_DATA, DIALS,
    EXCLUDE_LOW_PU_JSON, EXCLUDED_ERAS, EXCLUDED_LOW_PU_RUNS, GOLDEN_JSON_DATA, IDS, MODEL_MES,
    ME_SETS, MUON_JSON_DATA, OMS_DATA, PROMPT_RECO_PATTERN, PU_COVERAGE_SPLIT_POLICY, RR_DATA,
    SEED, SPLIT_POLICY, cached_runs, dials_folder)
from src.models.preprocessing import _moments


RR_COMPONENTS = {
    'muon': 'muon-muon', 'tracking': 'tracker-track',
    'pixel': 'tracker-pixel', 'strip': 'tracker-strip',
    'csc': 'csc-csc', 'dt': 'dt-dt', 'rpc': 'rpc-rpc', 'gem': 'gem-gem',
    'l1mu': 'l1t-l1tmu', 'hlt_muon': 'hlt-muons', 'lumi': 'lumi-lumi',
}


CAMPAIGN_FLAGS = {
    'dcs_rr_muon': 'rr_dcs',
}
# Main RR objects only; do not require inactive technical subcomponents.
RR_ALL_COMPONENTS = (*RR_COMPONENTS.values(), 'ecal-ecal', 'hcal-hcal',
                     'egamma-egamma', 'jetmet-jetmet', 'l1t-l1t', 'hlt-hlt')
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


def _integers(values, dtype, description):
    values = np.asarray(values)
    if (not np.isfinite(values).all() or (values < 0).any()
            or (values != np.floor(values)).any()
            or int(values.max(initial=0)) > np.iinfo(dtype).max):
        raise ValueError(f"Expected finite nonnegative integer {description}")
    return values.astype(dtype)


def _years(years):
    years = sorted(set(years))
    if not years or any(type(year) is not int or not 2000 <= year <= 2099 for year in years):
        raise ValueError("Expected one or more 20xx years")
    return years


def load_dcs(years):
    """Merge required annual snapshots; a missing year must not exclude every LS."""
    intervals = {}
    for year in _years(years):
        path = DCS_DATA / f"{year}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DCS metadata: {path}; collect this year first")
        annual = json.loads(path.read_text())
        if not isinstance(annual, dict) or not annual:
            raise ValueError(f"Expected a nonempty CMS run/LS DCS JSON: {path}")
        for run, ranges in annual.items():
            if not str(run).isdigit() or int(run) <= 0 or not isinstance(ranges, list):
                raise ValueError(f"Invalid DCS run: {path}")
            if run in intervals:
                raise ValueError(f"Duplicate DCS run across annual snapshots: {run}")
            for pair in ranges:
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(type(x) is not int for x in pair) or not 0 < pair[0] <= pair[1]):
                    raise ValueError(f"Invalid inclusive DCS LS range: {path}")
        intervals.update(annual)
    return intervals


def select(frame, intervals, phi_entries):
    """Select DCS-ready LS; retain phi ROOT fills as metadata, including zero."""
    entries = np.asarray(phi_entries)
    if entries.shape != (len(frame),) or not np.isfinite(entries).all() or (entries < 0).any():
        raise ValueError("Expected one nonnegative phi entry count per LS")
    runs, ls = frame.run_number.to_numpy(), frame.ls_number.to_numpy()
    passed, present = np.zeros(len(frame), dtype=bool), np.zeros(len(frame), dtype=bool)
    for run in np.unique(runs):
        rows = runs == run
        present[rows] = str(int(run)) in intervals
        for first, last in intervals.get(str(int(run)), []):
            passed |= rows & (ls >= first) & (ls <= last)
    result = pd.DataFrame({"phi_entries": entries, "dcs_run_present": present,
                           "dcs_pass": passed}, index=frame.index)
    result["exclusion"] = np.select(
        [~present, ~passed], ["DCS run absent", "DCS LS excluded"], default="Included")
    return result


def rr_verdict(counts):
    """Bad takes precedence; incomplete or absent verdicts stay unknown."""
    numbers = {key: value for key, value in counts.items() if isinstance(value, (int, float))}
    if any(value < 0 for value in numbers.values()):
        return "unknown"
    if numbers.get("BAD", 0) > 0:
        return "bad"
    if numbers.get("GOOD", 0) > 0 and all(value == 0 for key, value in numbers.items() if key != "GOOD"):
        return "good"
    return "unknown"


def rr_status_counts(ranges):
    """Count LS per status from one component's inclusive RR intervals."""
    if not isinstance(ranges, list):
        raise ValueError("Expected RR component LS ranges")
    counts, previous_end = {}, 0
    for row in ranges:
        first, last, status = row["start"], row["end"], row["status"]
        if (type(first) is not int or type(last) is not int
                or not previous_end < first <= last or not isinstance(status, str)):
            raise ValueError("Invalid or overlapping RR component LS ranges")
        counts[status] = counts.get(status, 0) + last-first+1
        previous_end = last
    return counts


def load_run_labels(years=None):
    """Keep the run-level Muon policy while reading stored RR LS intervals."""
    files = (sorted(RR_DATA.glob("[0-9][0-9][0-9][0-9].json")) if years is None
             else [RR_DATA / f"{year}.json" for year in _years(years)])
    if not files:
        raise FileNotFoundError("No annual RR JSON; collect RR metadata first")
    rows = []
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing RR metadata: {path}; collect this year first")
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
            raise ValueError("Expected annual RR JSON with a runs array")
        for run in payload["runs"]:
            if not isinstance(run, dict) or "run_number" not in run:
                raise ValueError("Invalid RR run record")
            components = run.get("components") or {}
            if not isinstance(components, dict):
                raise ValueError("Expected RR components")
            counts = rr_status_counts(components.get("muon-muon", []))
            rows.append(dict(run_number=run["run_number"],
                             label="unknown" if run.get("deleted") or run.get("rr_dataset") == "online"
                             else rr_verdict(counts)))
    labels = pd.DataFrame(rows, columns=["run_number", "label"])
    labels["run_number"] = _integers(pd.to_numeric(labels.run_number, errors="coerce"),
                                    np.int64, "RR run numbers")
    if ((labels.run_number <= 0).any() or labels.run_number.duplicated().any()
            or not labels.label.isin(("good", "bad", "unknown")).all()):
        raise ValueError("Expected unique run numbers and good/bad/unknown RR labels")
    return labels.set_index("run_number").label


def _rr_registry(frame):
    """Read the annual RR snapshots needed by a set of cached LS."""
    registry = {}
    years = frame.dataset.str.extract(r'/Run(20\d\d)', expand=False)
    if years.isna().any():
        raise ValueError('Dataset year is needed to match RR LS states')
    for year in sorted(years.unique()):
        path = RR_DATA/f'{year}.json'
        if not path.is_file():
            continue
        for row in json.loads(path.read_text())['runs']:
            run = int(row['run_number'])
            if run in registry:
                raise ValueError('Duplicate RR run across annual files')
            registry[run] = row
    return registry


def load_rr_components(frame):
    """Match Muon-related RR objects to their native Offline LS states."""
    registry = _rr_registry(frame)
    statuses = {f'rr_{name}_status': np.full(len(frame), 'MISSING', dtype=object)
                for name in RR_COMPONENTS}
    for run, positions in frame.groupby('run_number', sort=False).indices.items():
        row = registry.get(int(run), {})
        if row.get('deleted') or row.get('rr_dataset') == 'online':
            continue
        ls = frame.iloc[positions].ls_number.to_numpy()
        for name, key in RR_COMPONENTS.items():
            ranges = row.get('components', {}).get(key, [])
            rr_status_counts(ranges)
            for interval in ranges:
                selected = (ls >= interval['start']) & (ls <= interval['end'])
                statuses[f'rr_{name}_status'][positions[selected]] = interval['status']
    return pd.DataFrame(statuses, index=frame.index)


def load_rr_muon(frame):
    """Match Offline Muon statuses to LS; online records never certify LS."""
    registry = _rr_registry(frame)
    status = np.full(len(frame), 'MISSING', dtype=object)
    source = np.full(len(frame), '', dtype=object)
    bad_run = np.zeros(len(frame), dtype=bool)
    for run, positions in frame.groupby('run_number', sort=False).indices.items():
        row = registry.get(int(run), {})
        source[positions] = row.get('rr_dataset', '')
        if row.get('deleted') or row.get('rr_dataset') == 'online':
            continue
        ranges = row.get('components', {}).get('muon-muon', [])
        counts = rr_status_counts(ranges)
        bad_run[positions] = counts.get('BAD', 0) > 0
        ls = frame.iloc[positions].ls_number.to_numpy()
        for interval in ranges:
            selected = (ls >= interval['start']) & (ls <= interval['end'])
            status[positions[selected]] = interval['status']
    return pd.DataFrame(dict(rr_muon_status=status, rr_dataset=source, rr_bad_run=bad_run,
                             rr_label=np.select([status == 'GOOD', status == 'BAD'],
                                                ['good', 'bad'], default='unknown')),
                        index=frame.index)


def load_low_pu_runs(years):
    """Collect known Low-PU runs from official *_lowPU.json certification masks."""
    from src.data.metadata import validate_lumi_mask

    runs = set()
    for year in _years(years):
        path = MUON_JSON_DATA / f'{year}_lowPU.json'
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        validate_lumi_mask(payload)
        runs.update(int(run) for run in payload)
    return runs


def load_muon_json(years):
    """Union official annual Muon masks with their separately published low-PU masks."""
    from src.data.metadata import validate_lumi_mask

    intervals = {}
    for year in _years(years):
        paths = [MUON_JSON_DATA/f'{year}.json']
        if year in (2025, 2026):
            paths.append(MUON_JSON_DATA/f'{year}_lowPU.json')
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f'Missing official Muon JSON: {path}; run bash scripts/01_data/muon_cert.sh')
            payload = json.loads(path.read_text())
            validate_lumi_mask(payload)
            for run, ranges in payload.items():
                intervals.setdefault(run, []).extend(ranges)
    return intervals


def mask_pass(frame, intervals):
    """Match the standard inclusive CMS run/LS intervals without changing their bytes."""
    runs, ls = frame.run_number.to_numpy(), frame.ls_number.to_numpy()
    passed = np.zeros(len(frame), dtype=bool)
    for run in np.unique(runs):
        rows = runs == run
        for first, last in intervals.get(str(int(run)), []):
            passed |= rows & (ls >= first) & (ls <= last)
    return passed


def load_golden_json(years):
    from src.data.metadata import validate_lumi_mask

    intervals = {}
    for year in _years(years):
        path = GOLDEN_JSON_DATA/f'{year}.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing official Golden JSON: {path}; run bash scripts/01_data/golden_cert.sh')
        annual = json.loads(path.read_text())
        validate_lumi_mask(annual)
        intervals.update(annual)
    return intervals


def rr_all_good(frame):
    """Require native GOOD intervals for every selected main RR object."""
    registry = _rr_registry(frame)
    passed = np.ones(len(frame), dtype=bool)
    for run, positions in frame.groupby('run_number', sort=False).indices.items():
        row = registry.get(int(run), {})
        sections = frame.iloc[positions].ls_number.to_numpy()
        if row.get('deleted') or row.get('rr_dataset') == 'online':
            passed[positions] = False
            continue
        for component in RR_ALL_COMPONENTS:
            good = np.zeros(len(positions), dtype=bool)
            ranges = row.get('components', {}).get(component, [])
            rr_status_counts(ranges)
            for interval in ranges:
                if interval['status'] == 'GOOD':
                    good |= (sections >= interval['start']) & (sections <= interval['end'])
            passed[positions] &= good
    return passed


def quality_sources(years):
    """Identify the exact cached RR and certification snapshots."""
    files = []
    for year in _years(years):
        files.extend([RR_DATA/f'{year}.json', DCS_DATA/f'{year}.json',
                      MUON_JSON_DATA/f'{year}.json', GOLDEN_JSON_DATA/f'{year}.json'])
        if year in (2025, 2026):
            files.append(MUON_JSON_DATA/f'{year}_lowPU.json')
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}



def _pu_run_profiles(frame):
    """Summarize qualified LS using OMS luminosity, never histogram shapes or scores."""
    sources, tables = {}, []
    for year in sorted(frame.era.str[:4].unique()):
        path = OMS_DATA/f'{year}.json'
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        table = pd.DataFrame(json.loads(path.read_text())['lumisections'])
        tables.append(table[['run_number', 'lumisection_number', 'pileup',
                             'recorded_lumi_per_lumisection']])
    oms = pd.concat(tables, ignore_index=True).rename(columns={
        'lumisection_number': 'ls_number', 'recorded_lumi_per_lumisection': 'lumi'})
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
    profiles['eligible'] = profiles.good_ls.gt(0) & ~profiles.mandatory_bad_run
    return profiles.reset_index(), sources


def _partition_pu_runs(profiles, fractions=None):
    """Match PU profiles under exact year quotas; freeze Test before other roles."""
    fractions = fractions or dict(complexity_fit=.16, complexity_evaluate=.04,
                                 train=.40, validation=.20, test=.20)
    names, fractions = tuple(fractions), np.asarray(list(fractions.values()))
    if not np.isclose(fractions.sum(), 1):
        raise ValueError('PU role fractions must sum to one')
    profiles = profiles.loc[profiles.eligible].sort_values('run_number').reset_index(drop=True)
    if profiles.empty:
        raise ValueError('PU coverage needs quality-qualified non-Bad runs')
    quotas = {}
    for year, annual in profiles.groupby('year', sort=True):
        target = len(annual)*fractions
        counts = np.floor(target).astype(int)
        counts[np.argsort(-(target-counts), kind='stable')[:len(annual)-counts.sum()]] += 1
        quotas[year] = dict(zip(names, counts))
    mass = profiles[list(PU_GROUP_LUMI_COLUMNS)].to_numpy(float)
    missing = mass.sum(axis=1) == 0
    mass[missing] = profiles.loc[missing, list(PU_PROFILE_COLUMNS)].to_numpy(float)
    totals = mass.sum(axis=1, keepdims=True)
    features = np.divide(mass, totals, out=np.zeros_like(mass), where=totals > 0)
    column_total = features.sum(axis=0, keepdims=True)
    features = np.divide(features, column_total, out=np.zeros_like(features), where=column_total > 0)
    years = profiles.year.to_numpy()
    presence = profiles[list(PU_GROUP_COUNT_COLUMNS)].to_numpy(float) > 0
    required = np.zeros((len(names), len(PU_BIN_LABELS)), dtype=int)
    priority = [name for name in ('train', 'validation', 'test', 'complexity_fit',
                'complexity_evaluate', 'monitor', 'calibration') if name in names]
    for column, available in enumerate(presence.sum(axis=0)):
        for name in priority[:min(int(available), len(priority))]:
            required[names.index(name), column] = 1
        if 'validation' in names and available >= len(names)+1:
            required[names.index('validation'), column] = 2
        if 'train' in names and available >= len(names)+2:
            required[names.index('train'), column] = 2
    free = np.ones(len(profiles), dtype=bool)
    tie = np.random.default_rng(SEED).random(len(profiles))*1e-12
    roles = {name: set() for name in names}
    order = [name for name in ('test', 'train', 'validation', 'complexity_fit',
             'complexity_evaluate', 'monitor', 'calibration') if name in names]
    assignment = np.full(len(profiles), -1, dtype=int)
    for name in order[:-1]:
        role = names.index(name)
        remaining = {year: count[name] for year, count in quotas.items()}
        target = features.sum(axis=0)*fractions[names.index(name)]
        selected = np.zeros(features.shape[1])
        coverage = np.zeros(features.shape[1], dtype=int)
        for _ in range(sum(remaining.values())):
            available = free & np.asarray([remaining[year] > 0 for year in years])
            benefit = 2*features@(target-selected)-(features*features).sum(axis=1)+tie
            benefit += (presence & (coverage < required[role])).sum(axis=1)
            index = int(np.argmax(np.where(available, benefit, -np.inf)))
            if not available[index]:
                raise ValueError('PU allocation exhausted a physical-run year quota')
            roles[name].add(int(profiles.run_number.iloc[index]))
            selected += features[index]
            coverage += presence[index]
            free[index] = False
            assignment[index] = role
            remaining[years[index]] -= 1
    roles[order[-1]] = set(profiles.loc[free, 'run_number'].astype(int))
    assignment[free] = names.index(order[-1])
    # A few metadata-only swaps improve the joint profile balance, notably when
    # one rare operating condition is concentrated in an indivisible long run.
    # Test never moves, and swaps within the same year preserve every quota.
    for _ in range(12):
        best = (1e-12, None, None)
        error = np.asarray([features[assignment == role].sum(axis=0)
                            -features.sum(axis=0)*fraction for role, fraction in enumerate(fractions)])
        coverage = np.asarray([presence[assignment == role].sum(axis=0) for role in range(len(names))])
        movable = [role for role, name in enumerate(names) if name != 'test']
        for year in quotas:
            for offset, left in enumerate(movable):
                a = np.flatnonzero((assignment == left) & (years == year))
                for right in movable[offset+1:]:
                    b = np.flatnonzero((assignment == right) & (years == year))
                    if not len(a) or not len(b):
                        continue
                    delta = features[a, None]-features[None, b]
                    benefit = 2*((error[left]-error[right])*delta).sum(axis=2)-2*(delta*delta).sum(axis=2)
                    change = presence[a, None].astype(int)-presence[None, b].astype(int)
                    previous = np.maximum(required[left]-coverage[left], 0).sum()+np.maximum(required[right]-coverage[right], 0).sum()
                    after = (np.maximum(required[left]-coverage[left]+change, 0).sum(axis=2)
                             +np.maximum(required[right]-coverage[right]-change, 0).sum(axis=2))
                    benefit += previous-after
                    index = np.unravel_index(np.argmax(benefit), benefit.shape)
                    if benefit[index] > best[0]:
                        best = (float(benefit[index]), int(a[index[0]]), int(b[index[1]]))
        if best[1] is None:
            break
        a, b = best[1:]
        assignment[a], assignment[b] = assignment[b], assignment[a]
    roles = {name: set(profiles.loc[assignment == role, 'run_number'].astype(int))
             for role, name in enumerate(names)}
    for year, counts in quotas.items():
        annual = set(profiles.loc[profiles.year.eq(year), 'run_number'])
        if any(len(roles[name] & annual) != counts[name] for name in names):
            raise ValueError('PU allocation differs from its year-balanced role quotas')
    return roles


def _assign_pu_coverage_splits(frame, run_split=None, *, policy=PU_COVERAGE_SPLIT_POLICY,
                               campaign=DEFAULT_CAMPAIGN):
    """Freeze a shared PU-balanced run holdout, then allocate qualified LS."""
    if policy != PU_COVERAGE_SPLIT_POLICY or campaign not in CAMPAIGNS:
        raise ValueError('Unknown PU-balanced quality campaign')
    frame = frame.copy().drop(columns='validation_role', errors='ignore')
    if frame.groupby('run_number').dataset.nunique().gt(1).any():
        raise ValueError('Choose one processing per physical run before assigning roles')
    observed = set(frame.run_number)
    profiles = {}
    for name, prefix in CAMPAIGN_FLAGS.items():
        candidate = frame.assign(quality_pass=frame[f'{prefix}_pass'] & frame.eta_entries.gt(0))
        profiles[name], sources = _pu_run_profiles(candidate)
    baseline_roles = _partition_pu_runs(profiles[DEFAULT_CAMPAIGN])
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
        roles = _partition_pu_runs(developing,
            dict(complexity_fit=.20, complexity_evaluate=.05, train=.50, validation=.25))
        roles['test'] = observed-set().union(*roles.values())
    names = ('complexity_fit', 'complexity_evaluate', 'train', 'validation', 'test')
    if (set(roles) != set(names) or set().union(*roles.values()) != observed
            or any(roles[a] & roles[b] for i, a in enumerate(names) for b in names[i+1:])
            or set().union(*(roles[name] for name in names[:-1]))-eligible
            or not common.issubset(roles['test'])):
        raise ValueError('Run roles must be disjoint and preserve the shared blind Test')
    mandatory_bad = set(profile.loc[profile.mandatory_bad_run, 'run_number'])
    if not mandatory_bad.issubset(roles['test']):
        raise ValueError('Every RR-Muon Bad physical run must remain entirely in Test')
    membership = {run: name for name, members in roles.items() for run in members}
    prefix = CAMPAIGN_FLAGS[campaign]
    frame['campaign_pass'] = frame[f'{prefix}_pass']
    frame['campaign_run_pass'] = frame[f'{prefix}_run_pass']
    frame['quality_pass'] = frame.campaign_pass & frame.eta_entries.gt(0)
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
    destination = DATASET_OUT/'pu_coverage'
    destination.mkdir(parents=True, exist_ok=True)
    text = profile.to_csv(index=False)
    (destination/'run_profiles.csv').write_text(text)
    provenance = dict(policy=PU_COVERAGE_SPLIT_POLICY, campaign=campaign, seed=SEED,
        pu_edges=[0, 10, 20, 40, 60, None], fractions=dict(zip(names, (.16, .04, .40, .20, .20))),
        selection=f'LS-level {prefix}; every RR-Muon Bad run is mandatory Test',
        rr_all_components=list(RR_ALL_COMPONENTS),
        allocation='Shared PU-balanced Test frozen from RR-Muon-qualified runs; remaining roles use year quotas and recorded-luminosity PU profiles',
        failed_ls='Failed-quality development LS enter same_run_test, outside the independent run holdout',
        common_test_runs=sorted(int(run) for run in common),
        oms_sha256=sources, run_profiles_sha256=hashlib.sha256(text.encode()).hexdigest(),
        validation='All qualified Validation observations monitor training and calibrate the threshold',
        pu_group_runs_available={label: int(profile.loc[profile.eligible, column].gt(0).sum())
                                 for label, column in zip(PU_BIN_LABELS, PU_GROUP_COUNT_COLUMNS)})
    (destination/'metadata.json').write_text(json.dumps(provenance, indent=2)+'\n')
    return frame, roles, provenance


def assign_quality_splits(frame, run_split=None, *, policy=SPLIT_POLICY, campaign=DEFAULT_CAMPAIGN):
    frame, roles, _ = _assign_pu_coverage_splits(frame, run_split, policy=policy, campaign=campaign)
    return frame, roles


def apply_quality_splits(dataset, run_split=None, *, policy=SPLIT_POLICY, campaign=None):
    """Preserve run roles while retaining failed-quality LS in additional Test."""
    campaign = campaign or dataset.get('campaign', DEFAULT_CAMPAIGN)
    frame, roles, provenance = _assign_pu_coverage_splits(dataset['frame'], run_split,
                                                        policy=policy, campaign=campaign)
    result = dict(dataset, frame=frame, run_split=roles, split_policy=policy,
                  campaign=campaign, pu_coverage=provenance,
                  common_test_runs=provenance['common_test_runs'])
    result.pop('validation_roles', None)
    return result


def select_mes(dataset, names):
    """Choose model inputs after establishing the common cached LS and splits."""
    names = list(names)
    if not names or len(set(names)) != len(names) or any(name not in dataset['me_names'] for name in names):
        raise ValueError('Expected unique Monitoring Elements present in the loaded dataset')
    if names == dataset['me_names']:
        return dataset
    indices = [dataset['me_names'].index(name) for name in names]
    result = dict(dataset)
    result.pop('_shape_cache', None)
    result.pop('_prefit_override', None)
    result.pop('prefit_cache', None)
    result.update(me_names=names, histograms=[dataset['histograms'][me] for me in indices],
                  axes=[dataset['axes'][me] for me in indices],
                  totals=dataset['totals'][:, indices], root_entries=dataset['root_entries'][:, indices],
                  features=dataset['features'][:, np.ravel([[2*me, 2*me+1] for me in indices])])
    if names == list(ME_SETS['6ME']):
        result['me_set'] = '6ME'
    return result


def load_dataset(root=DIALS, *, split=True, years=None, prompt_reco=False, quality_split=False,
                 campaign=DEFAULT_CAMPAIGN):
    """Read cached Muon MEs and join native LS quality before run splitting.

    Campaign conditions are evaluated on every original cached LS. Whole-run
    eligibility is computed before zero-eta observations are excluded. No source
    histograms or metadata are modified, and no network calls are made.
    """
    if campaign not in CAMPAIGNS:
        raise ValueError('Unknown quality campaign')
    root = DIALS if root is None else Path(root)
    runs = pd.DataFrame(cached_runs(root), columns=["dataset", "run_number"])
    if split or prompt_reco or quality_split:
        runs = runs.loc[runs.dataset.str.contains(PROMPT_RECO_PATTERN, na=False)].copy()
        run_eras = runs.dataset.str.extract(r"Run(20\d\d[A-Z])")[0]
        runs = runs.loc[~run_eras.isin(EXCLUDED_ERAS)].copy()
    run_years = runs.dataset.str.extract(r"/Run(20\d\d)")[0]
    if years is not None:
        runs = runs.loc[run_years.isin([str(year) for year in _years(years)])].copy()
        run_years = run_years.loc[runs.index]
    if runs.empty or runs.duplicated(["dataset", "run_number"]).any():
        raise ValueError("Expected nonempty unique cached dataset/run pairs")
    if run_years.isna().any():
        raise ValueError("Cannot determine DCS year from a cached dataset name")
    selected_years = sorted(run_years.astype(int).unique().tolist())
    if split or prompt_reco or quality_split:
        excluded_runs = set(EXCLUDED_LOW_PU_RUNS)
        if EXCLUDE_LOW_PU_JSON:
            excluded_runs |= load_low_pu_runs(selected_years)
        low_pu_mask = runs.run_number.isin(excluded_runs)
        if low_pu_mask.any():
            print(f"Excluded {int(low_pu_mask.sum())} known Low-PU runs", flush=True)
            runs = runs.loc[~low_pu_mask].copy()
            if runs.empty:
                raise ValueError("No runs remain after excluding known Low-PU runs")
            selected_years = sorted(runs.dataset.str.extract(r"/Run(20\d\d)")[0].astype(int).unique().tolist())
    if (split or prompt_reco or quality_split) and runs.run_number.duplicated(keep=False).any():
        repeated = runs.loc[runs.run_number.duplicated(keep=False), ["run_number", "dataset"]]
        raise ValueError("Multiple PromptReco processings for the same run; select one cache processing "
                         "per run:\n" + repeated.to_string(index=False))
    if split or quality_split:
        labels = load_run_labels(selected_years)
    else:
        available_years = [year for year in selected_years if (RR_DATA / f"{year}.json").is_file()]
        missing_years = sorted(set(selected_years) - set(available_years))
        if missing_years:
            print(f"RR metadata unavailable for {missing_years}; their labels remain unknown", flush=True)
        labels = load_run_labels(available_years) if available_years else pd.Series(dtype="object")
    runs["label"] = runs.run_number.map(labels).fillna("unknown")
    runs["era"] = runs.dataset.str.extract(r"Run(20\d\d[A-Z])")[0].fillna("unknown")
    run_split = {'test': set(runs.run_number)}
    ready = [all((dials_folder(row.dataset, row.run_number, root=root) / f"{stem}.parquet").exists()
                 for stem in MODEL_MES) for row in runs.itertuples()]
    expected_runs = len(runs)
    runs = runs.loc[ready].copy()
    if runs.empty:
        raise ValueError("No complete runs in the DIALS cache")
    selected_years = sorted(runs.dataset.str.extract(r"/Run(20\d\d)")[0].astype(int).unique().tolist())
    intervals = load_dcs(selected_years)
    runs["ls_count"] = [pq.read_metadata(dials_folder(row.dataset, row.run_number, root=root)
                                         / f"{MODEL_MES[0]}.parquet").num_rows
                        for row in runs.itertuples()]
    print(f"Using {len(runs)}/{expected_runs} complete runs from the current cache", flush=True)
    total_rows = int(runs.ls_count.sum())
    n_mes = len(MODEL_MES)
    eta_me = next(me for me in MODEL_MES if me.endswith("__GlbMuon_Glb_eta"))
    phi_me = next(me for me in MODEL_MES if me.endswith("__GlbMuon_Glb_phi"))
    histograms, axes = [None] * n_mes, [None] * n_mes
    totals = np.empty((total_rows, n_mes), dtype=np.int64)
    root_entries = np.empty((total_rows, n_mes), dtype=np.int64)
    features = np.empty((total_rows, 2 * n_mes), dtype=np.float64)
    frames, start = [], 0
    for index, row in enumerate(runs.itertuples(), 1):
        folder = dials_folder(row.dataset, row.run_number, root=root)
        expected_ls, entries = None, {}
        stop = start + int(row.ls_count)
        for target, stem in enumerate(MODEL_MES):
            path = folder / f"{stem}.parquet"
            cached = pd.read_parquet(path, columns=["ls_number", "entries", "data", "x_min", "x_max", "x_bin"])
            cached = cached.sort_values("ls_number")
            ls = _integers(cached.ls_number.to_numpy(), np.int64, f"LS identifiers: {path}")
            if len(ls) == 0 or (ls == 0).any() or len(np.unique(ls)) != len(ls):
                raise ValueError(f"Empty, nonpositive or duplicate LS: {path}")
            if len(ls) != row.ls_count:
                raise ValueError(f"Cached ME LS count differs for run {row.run_number}")
            if expected_ls is None:
                expected_ls = ls
            elif not np.array_equal(ls, expected_ls):
                raise ValueError(f"ME LS coverage differs: {path}")
            try:
                contents = np.stack(cached.data.to_numpy())
            except ValueError as error:
                raise ValueError(f"Inconsistent histogram lengths: {path}") from error
            if contents.ndim != 2 or contents.shape[1] == 0:
                raise ValueError(f"Invalid histogram dimensions: {path}")
            contents = _integers(contents, np.int32, f"histogram contents: {path}")
            fills = _integers(cached.entries.to_numpy(), np.int64, f"ROOT entries: {path}")
            axis = cached[["x_min", "x_max", "x_bin"]].to_numpy(dtype=np.float64)
            if (not np.isfinite(axis).all() or not (axis == axis[0]).all()
                    or axis[0, 0] >= axis[0, 1] or axis[0, 2] != contents.shape[1]):
                raise ValueError(f"Invalid or changing histogram axis: {path}")
            low, high, bins = axis[0]
            if axes[target] is None:
                axes[target] = {"low": float(low), "high": float(high), "stem": stem,
                                "edges": np.linspace(low, high, int(bins) + 1)}
                histograms[target] = np.empty((total_rows, int(bins)), dtype=np.int32)
            elif (low != axes[target]["low"] or high != axes[target]["high"]
                  or bins != histograms[target].shape[1]):
                raise ValueError(f"Histogram axis differs between runs: {path}")
            histograms[target][start:stop] = contents
            totals[start:stop, target] = contents.sum(axis=1, dtype=np.int64)
            root_entries[start:stop, target] = fills
            features[start:stop, 2*target:2*target+2] = _moments(contents, low, high)
            entries[stem] = fills
        global_entries = [fills for me, fills in entries.items()
                          if me.startswith(("Muons__Isolation__global__", "Muons__MuonRecoAnalyzer__GlbMuon_Glb_"))]
        if any(not np.array_equal(global_entries[0], other) for other in global_entries[1:]):
            raise ValueError(f"Shared GlbMuon ROOT entries differ: run {row.run_number}")
        frame = pd.DataFrame({"dataset": row.dataset, "run_number": row.run_number,
                              "ls_number": expected_ls, "era": row.era, "eta_entries": entries[eta_me]})
        frame["label"] = row.label
        frame["split"] = next(name for name, members in run_split.items() if row.run_number in members)
        frames.append(frame)
        start = stop
        if index % 100 == 0:
            print(f"Loaded {index}/{len(runs)} runs", flush=True)
    frame = pd.concat(frames, ignore_index=True)[IDS + ["era", "label", "split", "eta_entries"]]
    frame = frame.join(select(frame, intervals, root_entries[:, MODEL_MES.index(phi_me)]))
    dcs_mask = frame.dcs_pass.to_numpy(dtype=bool)
    excluded_dcs = int((~dcs_mask).sum())
    if excluded_dcs:
        frame = frame.loc[dcs_mask].reset_index(drop=True)
        features = features[dcs_mask]
        histograms = [histogram[dcs_mask] for histogram in histograms]
        totals = totals[dcs_mask]
        root_entries = root_entries[dcs_mask]
        print(f'Excluded {excluded_dcs:,} LS outside DCS-only JSON', flush=True)
    frame = frame.join(load_rr_muon(frame))
    frame['label'] = frame.rr_label
    components = load_rr_components(frame)
    frame = frame.join(components[[name for name in components if name not in frame]])
    frame['muon_json_pass'] = mask_pass(frame, load_muon_json(selected_years))
    frame['golden_json_pass'] = mask_pass(frame, load_golden_json(selected_years))
    frame['rr_muon_pass'] = frame.rr_muon_status.eq('GOOD')
    frame['rr_dcs_pass'] = frame.rr_muon_status.eq('GOOD') & frame.dcs_pass
    frame['rr_all_pass'] = rr_all_good(frame)
    frame['golden_rr_all_pass'] = frame.golden_json_pass & frame.rr_all_pass
    for name in CAMPAIGN_FLAGS.values():
        if f'{name}_pass' in frame:
            frame[f'{name}_run_pass'] = frame[f'{name}_pass'].groupby(frame.run_number).transform('all')
    frame['label'] = np.select([frame.rr_label.eq('bad') | ~frame.dcs_pass, frame.rr_dcs_pass],
                               ['bad', 'good'], default='unknown')
    prefix = CAMPAIGN_FLAGS[campaign]
    frame['campaign_pass'] = frame[f'{prefix}_pass']
    frame['campaign_run_pass'] = frame[f'{prefix}_run_pass']
    frame['quality_pass'] = frame.campaign_pass & frame.eta_entries.gt(0)
    dataset = {"frame": frame, "histograms": histograms, "totals": totals,
            "root_entries": root_entries, "axes": axes,
            "features": features, "me_names": list(MODEL_MES),
            "campaign": campaign, "quality_sources": quality_sources(selected_years),
            "excluded_dcs_ls": excluded_dcs,
            "run_split": {name: sorted(int(run) for run in members & set(frame.run_number))
                          for name, members in run_split.items()}}
    positive_eta = dataset['frame'].eta_entries.gt(0).to_numpy()
    excluded = int((~positive_eta).sum())
    dataset['excluded_zero_eta_ls'] = excluded
    if excluded:
        dataset['frame'] = dataset['frame'].loc[positive_eta].reset_index(drop=True)
        dataset['features'] = features[positive_eta]
        dataset['histograms'] = [histogram[positive_eta] for histogram in histograms]
        dataset['totals'] = totals[positive_eta]
        dataset['root_entries'] = root_entries[positive_eta]
        dataset['run_split'] = {name: sorted(int(run) for run in members & set(dataset['frame'].run_number))
                                for name, members in run_split.items()}
        print(f'Excluded {excluded:,} LS with zero Global Muon eta ROOT entries', flush=True)
    oms_tables = []
    for year in selected_years:
        oms_path = OMS_DATA / f'{year}.json'
        if oms_path.is_file():
            table = pd.DataFrame(json.loads(oms_path.read_text())['lumisections'])
            oms_tables.append(table[['run_number', 'lumisection_number', 'pileup', 'recorded_lumi_per_lumisection']])
    if len(oms_tables) == len(selected_years):
        oms = pd.concat(oms_tables, ignore_index=True).rename(columns={'lumisection_number': 'ls_number'})
        matched = dataset['frame'][['run_number', 'ls_number']].merge(
            oms, on=['run_number', 'ls_number'], how='left', validate='many_to_one', sort=False)
        lumi = matched.recorded_lumi_per_lumisection.to_numpy(dtype=float)
        pileup = matched.pileup.to_numpy(dtype=float)
        valid_oms = np.isfinite(lumi) & (lumi >= 0) & np.isfinite(pileup) & (pileup >= 0)
        excluded_oms = int((~valid_oms).sum())
        dataset['excluded_missing_oms_ls'] = excluded_oms
        if excluded_oms:
            dataset['frame'] = dataset['frame'].loc[valid_oms].reset_index(drop=True)
            dataset['features'] = dataset['features'][valid_oms]
            dataset['histograms'] = [histogram[valid_oms] for histogram in dataset['histograms']]
            dataset['totals'] = dataset['totals'][valid_oms]
            dataset['root_entries'] = dataset['root_entries'][valid_oms]
            dataset['run_split'] = {name: sorted(int(run) for run in members & set(dataset['frame'].run_number))
                                    for name, members in run_split.items()}
            print(f'Excluded {excluded_oms:,} LS with missing OMS luminosity or pile-up', flush=True)
    if split or quality_split:
        dataset = apply_quality_splits(dataset, campaign=campaign)
    return dataset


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
            path = OMS_DATA/f'{year}.json'
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    for hist in dataset['histograms']:
        digest.update(memoryview(np.ascontiguousarray(hist)))
    return digest.hexdigest()
