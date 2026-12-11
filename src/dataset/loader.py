"""Load cached DIALS Muon histograms and join DCS, RR, Muon/Golden, and exclusion masks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import (CAMPAIGNS, DEFAULT_CAMPAIGN, DCS_DATA, DIALS,
                        EXCLUSIONS_DATA, GOLDEN_JSON_DATA, IDS, MODEL_MES,
                        MUON_JSON_DATA, PROMPT_RECO_PATTERN, cached_runs,
                        dials_folder)
from src.dataset.metadata_io import (
    load_oms_ls, load_oms_runs, load_rr_registry,
    oms_ls_path, oms_runs_sha256, rr_year_dir, rr_year_files,
)


RR_COMPONENTS = {
    'muon': 'muon-muon', 'tracking': 'tracker-track',
    'pixel': 'tracker-pixel', 'strip': 'tracker-strip',
    'csc': 'csc-csc', 'dt': 'dt-dt', 'rpc': 'rpc-rpc', 'gem': 'gem-gem',
    'l1t': 'l1t-l1t', 'l1mu': 'l1t-l1tmu', 'hlt_muon': 'hlt-muons', 'lumi': 'lumi-lumi',
}
MUON6_STATUS_COLUMNS = (
    'rr_l1t_status', 'rr_l1mu_status', 'rr_dt_status',
    'rr_rpc_status', 'rr_gem_status', 'rr_csc_status',
)
CAMPAIGN_FLAGS = {
    'dcs_rr_muon': 'rr_dcs',
}
# Main RR objects only; do not require inactive technical subcomponents.
RR_ALL_COMPONENTS = (*RR_COMPONENTS.values(), 'ecal-ecal', 'hcal-hcal',
                     'egamma-egamma', 'jetmet-jetmet', 'hlt-hlt')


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
            raise FileNotFoundError(f"Missing DCS metadata: {path}; run bash scripts/fetch/metadata.sh dcs")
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
    registry = load_rr_registry(years, components=('muon-muon',))
    rows = []
    for run_number, run in registry.items():
        components = run.get("components") or {}
        counts = rr_status_counts(components.get("muon-muon", []))
        rows.append(dict(run_number=run_number,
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
    years = frame.dataset.str.extract(r'/Run(20\d\d)', expand=False)
    if years.isna().any():
        raise ValueError('Dataset year is needed to match RR LS states')
    available = [int(year) for year in sorted(years.unique())
                 if (rr_year_dir(int(year)) / 'runs.csv').is_file()]
    return load_rr_registry(available) if available else {}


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


def load_exclusions(path=EXCLUSIONS_DATA, years=None):
    """Read official CAF/OMS exclusions from metadata/exclusions.json."""
    from src.fetch.metadata import validate_lumi_mask

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing exclusions metadata: {path}')
    raw_bytes = path.read_bytes()
    payload = json.loads(raw_bytes)
    if not isinstance(payload, dict):
        raise ValueError(f'Expected JSON object in {path}')
    eras = tuple(sorted({
        str(entry['era'] if isinstance(entry, dict) else entry)
        for entry in payload.get('eras', [])
    }))
    explicit_runs = {
        int(entry['run_number'] if isinstance(entry, dict) else entry)
        for entry in payload.get('runs', [])
    }

    # OMS run-level rules (e.g., l1_hlt_mode == 'high_pu')
    oms_cfg = payload.get('oms_run_rules') or {}
    oms_runs = set()
    oms_run_files = {}
    if oms_cfg.get('enabled', False):
        bad_modes = {str(m) for m in oms_cfg.get('exclude_l1_hlt_modes', [])}
        oms_run_files = oms_runs_sha256(years)
        runs_df = load_oms_runs(years)
        if not runs_df.empty and 'l1_hlt_mode' in runs_df.columns:
            matched = runs_df.loc[runs_df['l1_hlt_mode'].fillna('').astype(str).isin(bad_modes), 'run_number']
            oms_runs.update(int(r) for r in matched)

    # Official CAF low-PU / low-E / RefToRef JSON masks
    mask_cfg = payload.get('lumi_masks') or {}
    mask_files = {}
    mask_whole_runs = set()
    ls_intervals = {}
    if mask_cfg.get('enabled', False):
        nominal_muon_runs = set()
        muon_files = (
            [MUON_JSON_DATA / f'{y}.json' for y in _years(years)]
            if years is not None else sorted(MUON_JSON_DATA.glob('[0-9][0-9][0-9][0-9].json'))
        )
        for mpath in muon_files:
            if mpath.is_file():
                nominal_muon_runs.update(int(r) for r in json.loads(mpath.read_text()))
        for rel in mask_cfg.get('files', []):
            mask_path = Path(rel)
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f'Missing exclusion mask: {mask_path}; run bash scripts/fetch/metadata.sh special')
            mask_bytes = mask_path.read_bytes()
            mask_payload = json.loads(mask_bytes)
            validate_lumi_mask(mask_payload)
            mask_files[str(mask_path)] = hashlib.sha256(mask_bytes).hexdigest()
            for run_str, ranges in mask_payload.items():
                run_num = int(run_str)
                if run_num in nominal_muon_runs:
                    ls_intervals.setdefault(str(run_num), []).extend(ranges)
                else:
                    mask_whole_runs.add(run_num)

    all_whole_runs = explicit_runs | oms_runs | mask_whole_runs
    return dict(
        path=str(path),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        eras=eras,
        explicit_runs=sorted(explicit_runs),
        oms_excluded_runs=sorted(oms_runs),
        oms_run_files=oms_run_files,
        lumi_mask_whole_runs=sorted(mask_whole_runs),
        lumi_mask_files=mask_files,
        ls_intervals=ls_intervals,
        runs=all_whole_runs,
    )


def load_muon_json(years):
    """Load official annual nominal-pp Muon certification masks."""
    from src.fetch.metadata import validate_lumi_mask

    intervals = {}
    for year in _years(years):
        path = MUON_JSON_DATA / f'{year}.json'
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing official Muon JSON: {path}; run bash scripts/fetch/metadata.sh muon')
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
    from src.fetch.metadata import validate_lumi_mask

    intervals = {}
    for year in _years(years):
        path = GOLDEN_JSON_DATA / f'{year}.json'
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing official Golden JSON: {path}; run bash scripts/fetch/metadata.sh golden')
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
        files.extend([*rr_year_files(year), DCS_DATA / f'{year}.json',
                      MUON_JSON_DATA / f'{year}.json', GOLDEN_JSON_DATA / f'{year}.json'])
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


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
    exclusions = load_exclusions(years=years) if (split or prompt_reco or quality_split) else None
    if split or prompt_reco or quality_split:
        runs = runs.loc[runs.dataset.str.contains(PROMPT_RECO_PATTERN, na=False)].copy()
        run_eras = runs.dataset.str.extract(r"Run(20\d\d[A-Z])")[0]
        era_mask = run_eras.isin(exclusions['eras'])
        if era_mask.any():
            print(f"Excluded {int(era_mask.sum())} runs from excluded eras {list(exclusions['eras'])} "
                  f"({exclusions['path']})", flush=True)
            runs = runs.loc[~era_mask].copy()
    run_years = runs.dataset.str.extract(r"/Run(20\d\d)")[0]
    if years is not None:
        runs = runs.loc[run_years.isin([str(year) for year in _years(years)])].copy()
        run_years = run_years.loc[runs.index]
    if runs.empty or runs.duplicated(["dataset", "run_number"]).any():
        raise ValueError("Expected nonempty unique cached dataset/run pairs")
    if run_years.isna().any():
        raise ValueError("Cannot determine DCS year from a cached dataset name")
    selected_years = sorted(run_years.astype(int).unique().tolist())
    if exclusions is not None:
        run_mask = runs.run_number.isin(exclusions['runs'])
        if run_mask.any():
            print(f"Excluded {int(run_mask.sum())} runs from {exclusions['path']}", flush=True)
            runs = runs.loc[~run_mask].copy()
            if runs.empty:
                raise ValueError(f"No runs remain after applying {exclusions['path']}")
            selected_years = sorted(runs.dataset.str.extract(r"/Run(20\d\d)")[0].astype(int).unique().tolist())
    if (split or prompt_reco or quality_split) and runs.run_number.duplicated(keep=False).any():
        repeated = runs.loc[runs.run_number.duplicated(keep=False), ["run_number", "dataset"]]
        raise ValueError("Multiple PromptReco processings for the same run; select one cache processing "
                         "per run:\n" + repeated.to_string(index=False))
    if split or quality_split:
        labels = load_run_labels(selected_years)
    else:
        available_years = [year for year in selected_years if (rr_year_dir(year) / 'runs.csv').is_file()]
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
    excluded_mask_ls = 0
    if exclusions is not None and exclusions['ls_intervals']:
        keep_ls = ~mask_pass(frame, exclusions['ls_intervals'])
        excluded_mask_ls = int((~keep_ls).sum())
        if excluded_mask_ls:
            frame = frame.loc[keep_ls].reset_index(drop=True)
            features = features[keep_ls]
            histograms = [histogram[keep_ls] for histogram in histograms]
            totals = totals[keep_ls]
            root_entries = root_entries[keep_ls]
            print(f'Excluded {excluded_mask_ls:,} LS from {exclusions["path"]} lumi_masks', flush=True)
    frame = frame.join(load_rr_muon(frame))
    frame['label'] = frame.rr_label
    components = load_rr_components(frame)
    frame = frame.join(components[[name for name in components if name not in frame]])
    frame['muon_json_pass'] = mask_pass(frame, load_muon_json(selected_years))
    frame['golden_json_pass'] = mask_pass(frame, load_golden_json(selected_years))
    frame['rr_muon_pass'] = frame.rr_muon_status.eq('GOOD')
    frame['rr_muon6_pass'] = frame[list(MUON6_STATUS_COLUMNS)].eq('GOOD').all(axis=1)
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
    frame['quality_pass'] = frame.campaign_pass & frame.rr_muon6_pass & frame.eta_entries.gt(0)
    dataset = {"frame": frame, "histograms": histograms, "totals": totals,
               "root_entries": root_entries, "axes": axes,
               "features": features, "me_names": list(MODEL_MES),
               "campaign": campaign, "quality_sources": quality_sources(selected_years),
               "excluded_dcs_ls": excluded_dcs,
               "excluded_mask_ls": excluded_mask_ls,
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
    if all(oms_ls_path(year).is_file() for year in selected_years):
        oms = load_oms_ls(selected_years)[['run_number', 'ls_number', 'pileup', 'recorded_lumi']]
        matched = dataset['frame'][['run_number', 'ls_number']].merge(
            oms, on=['run_number', 'ls_number'], how='left', validate='many_to_one', sort=False)
        lumi = matched.recorded_lumi.to_numpy(dtype=float)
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
        from src.dataset.splits import apply_quality_splits
        dataset = apply_quality_splits(dataset, campaign=campaign)
    return dataset
