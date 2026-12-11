"""Shared CSV readers, writers, and file-hash helpers for OMS and Run Registry metadata."""

import hashlib
from pathlib import Path

import pandas as pd

from src.config import OMS_LS_DATA, OMS_RUNS_DATA, RR_DATA


ACTIVE_RR_COMPONENTS = (
    'muon-muon', 'tracker-track', 'tracker-pixel', 'tracker-strip',
    'csc-csc', 'dt-dt', 'rpc-rpc', 'gem-gem',
    'l1t-l1t', 'l1t-l1tmu', 'hlt-hlt', 'hlt-muons',
    'ecal-ecal', 'hcal-hcal', 'egamma-egamma', 'jetmet-jetmet', 'lumi-lumi',
)
OMS_LS_COLUMNS = ('run_number', 'ls', 'delivered_lumi', 'recorded_lumi', 'pileup')


def _normalize_years(years):
    years = sorted(set(int(y) for y in years))
    if not years or any(not 2000 <= y <= 2099 for y in years):
        raise ValueError('Expected one or more 20xx years')
    return years


def oms_ls_path(year):
    return OMS_LS_DATA / f'{int(year)}.csv'


def oms_runs_path(year):
    return OMS_RUNS_DATA / f'{int(year)}.csv'


def rr_year_dir(year):
    return RR_DATA / str(int(year))


def available_rr_years():
    return sorted(
        int(p.name) for p in RR_DATA.iterdir()
        if p.is_dir() and p.name.isdigit() and len(p.name) == 4 and (p / 'runs.csv').is_file()
    )


def rr_year_files(year):
    folder = rr_year_dir(year)
    runs_csv = folder / 'runs.csv'
    if not runs_csv.is_file():
        raise FileNotFoundError(f'Missing RR metadata: {runs_csv}; collect this year first')
    files = [runs_csv]
    for comp in ACTIVE_RR_COMPONENTS:
        path = folder / f'{comp}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing RR component CSV: {path}')
        files.append(path)
    return files


def oms_ls_sha256(years):
    result = {}
    for year in _normalize_years(years):
        path = oms_ls_path(year)
        if not path.is_file():
            raise FileNotFoundError(f'Missing OMS LS metadata: {path}; run bash scripts/fetch/metadata.sh oms')
        result[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def oms_runs_sha256(years=None):
    paths = (
        [oms_runs_path(y) for y in _normalize_years(years)]
        if years is not None else sorted(OMS_RUNS_DATA.glob('[0-9][0-9][0-9][0-9].csv'))
    )
    result = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Missing OMS run metadata: {path}; run bash scripts/fetch/metadata.sh oms_runs')
        result[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def load_oms_ls(years):
    """Load annual OMS per-LS CSVs with canonical columns (run_number, ls_number, ...)."""
    tables = []
    for year in _normalize_years(years):
        path = oms_ls_path(year)
        if not path.is_file():
            raise FileNotFoundError(f'Missing OMS LS metadata: {path}; run bash scripts/fetch/metadata.sh oms')
        table = pd.read_csv(path)
        missing = [c for c in OMS_LS_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f'Missing columns {missing} in {path}')
        table = table[list(OMS_LS_COLUMNS)].rename(columns={'ls': 'ls_number'}).assign(year=int(year))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def load_oms_runs(years=None):
    """Load annual OMS per-run CSVs."""
    paths = (
        [oms_runs_path(y) for y in _normalize_years(years)]
        if years is not None else sorted(OMS_RUNS_DATA.glob('[0-9][0-9][0-9][0-9].csv'))
    )
    tables = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Missing OMS run metadata: {path}; run bash scripts/fetch/metadata.sh oms_runs')
        tables.append(pd.read_csv(path))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=['run_number'])


def load_rr_registry(years=None, *, components=None):
    """Reconstruct per-run RR records from metadata/rr/{year}/runs.csv and component CSVs."""
    selected_years = available_rr_years() if years is None else _normalize_years(years)
    if not selected_years:
        raise FileNotFoundError('No annual RR metadata under metadata/rr/; collect RR metadata first')
    comp_list = ACTIVE_RR_COMPONENTS if components is None else tuple(components)
    registry = {}
    for year in selected_years:
        folder = rr_year_dir(year)
        runs_csv = folder / 'runs.csv'
        if not runs_csv.is_file():
            raise FileNotFoundError(f'Missing RR metadata: {runs_csv}; collect this year first')
        runs_df = pd.read_csv(runs_csv, keep_default_na=False)
        for row in runs_df.itertuples(index=False):
            run = int(row.run_number)
            if run in registry:
                raise ValueError(f'Duplicate RR run across annual directories: {run}')
            deleted = str(row.deleted).strip().lower() in ('true', '1')
            registry[run] = dict(
                run_number=run,
                rr_dataset=str(row.rr_dataset),
                deleted=deleted,
                components={},
            )
        for comp in comp_list:
            cpath = folder / f'{comp}.csv'
            if not cpath.is_file():
                continue
            cdf = pd.read_csv(cpath, keep_default_na=False)
            if cdf.empty:
                continue
            for row in cdf.itertuples(index=False):
                rec = registry.get(int(row.run_number))
                if rec is None:
                    raise ValueError(f'Component row for unknown run {row.run_number} in {cpath}')
                rec['components'].setdefault(comp, []).append(dict(
                    start=int(row.start),
                    end=int(row.end),
                    status=str(row.status),
                    comment=str(row.comment),
                    cause='',
                ))
    return registry


def write_oms_ls_csv(year, df):
    """Write sorted OMS per-LS CSV atomically."""
    out = oms_ls_path(year)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = df[list(OMS_LS_COLUMNS)].sort_values(['run_number', 'ls'], kind='stable').reset_index(drop=True)
    tmp = out.with_suffix('.csv.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(out)
    return out


def write_oms_runs_csv(year, runs):
    """Write sorted OMS per-run CSV atomically."""
    out = oms_runs_path(year)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in sorted(runs, key=lambda x: int(x['run_number'])):
        rows.append({k: (';'.join(str(v) for v in val) if isinstance(val, list) else val)
                     for k, val in rec.items()})
    frame = pd.DataFrame(rows)
    if 'run_number' in frame.columns:
        cols = ['run_number'] + [c for c in frame.columns if c != 'run_number']
        frame = frame[cols]
    tmp = out.with_suffix('.csv.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(out)
    return out


def write_rr_year_csv(year, records):
    """Write metadata/rr/{year}/runs.csv and 17 active component CSVs atomically."""
    folder = rr_year_dir(year)
    folder.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: int(r['run_number']))
    runs_df = pd.DataFrame([
        dict(run_number=int(r['run_number']), rr_dataset=str(r.get('rr_dataset', '')),
             deleted=bool(r.get('deleted', False)))
        for r in ordered
    ], columns=['run_number', 'rr_dataset', 'deleted'])
    tmp = folder / 'runs.csv.tmp'
    runs_df.to_csv(tmp, index=False)
    tmp.replace(folder / 'runs.csv')

    for comp in ACTIVE_RR_COMPONENTS:
        crows = []
        for r in ordered:
            rn = int(r['run_number'])
            for iv in (r.get('components') or {}).get(comp, []):
                crows.append(dict(
                    run_number=rn,
                    start=int(iv['start']),
                    end=int(iv['end']),
                    status=str(iv['status']),
                    comment=str(iv.get('comment', '')),
                ))
        cdf = pd.DataFrame(crows, columns=['run_number', 'start', 'end', 'status', 'comment'])
        ctmp = folder / f'{comp}.csv.tmp'
        cdf.to_csv(ctmp, index=False)
        ctmp.replace(folder / f'{comp}.csv')
    return folder
