"""Build and cache filtered, split, and grouped datasets under output/02_dataset/."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (CAMPAIGNS, DATASET_OUT, DEFAULT_CAMPAIGN, DIALS, EXCLUSIONS_DATA,
                        LS_MODES, MODEL_MES, PROMPT_RECO_PATTERN, SEED, SPLIT_POLICY,
                        cached_runs, dials_folder)
from src.dataset.loader import load_dataset, load_exclusions, quality_sources
from src.dataset.grouping import group_lumisections, grouping_scope
from src.dataset.metadata_io import oms_ls_path, oms_ls_sha256
from src.dataset.splits import apply_quality_splits, fingerprint
from src.prefit.complexity import selection_source_fingerprint


SCHEMA_VERSION = 'built_dataset_v1'
DEFAULT_YEARS = (2024, 2025, 2026)


def source_signature(root=DIALS, *, years=DEFAULT_YEARS, campaign=DEFAULT_CAMPAIGN,
                     prompt_reco=True):
    """Hash all source metadata, filters, and cached DIALS run inventories."""
    root = Path(root)
    years = sorted(set(int(y) for y in years))
    runs = cached_runs(root)
    inventory = []
    for row in runs:
        folder = dials_folder(row['dataset'], row['run_number'], root=root)
        stats = []
        for stem in MODEL_MES:
            path = folder / f'{stem}.parquet'
            if path.is_file():
                st = path.stat()
                stats.append((stem, st.st_size, int(st.st_mtime_ns)))
        inventory.append((row['dataset'], row['run_number'], stats))
    oms_hashes = oms_ls_sha256([y for y in years if oms_ls_path(y).is_file()]) if any(
        oms_ls_path(y).is_file() for y in years) else {}
    exclusions = load_exclusions(EXCLUSIONS_DATA, years=years)
    payload = dict(
        schema_version=SCHEMA_VERSION,
        years=years,
        campaign=campaign,
        prompt_reco=bool(prompt_reco),
        prompt_reco_pattern=PROMPT_RECO_PATTERN,
        exclusions_sha256=exclusions['sha256'],
        exclusions_lumi_mask_files=exclusions['lumi_mask_files'],
        exclusions_oms_run_files=exclusions['oms_run_files'],
        me_names=list(MODEL_MES),
        seed=SEED,
        split_policy=SPLIT_POLICY,
        quality_sources=quality_sources(years),
        oms_sha256=oms_hashes,
        dials_inventory=inventory,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _serialize_axes(axes):
    return [dict(low=float(a['low']), high=float(a['high']), stem=str(a['stem']),
                 edges=np.asarray(a['edges'], dtype=np.float64).tolist()) for a in axes]


def _deserialize_axes(axes):
    return [dict(low=float(a['low']), high=float(a['high']), stem=str(a['stem']),
                 edges=np.asarray(a['edges'], dtype=np.float64)) for a in axes]


def _write_split_counts(frame, destination):
    tmp = destination / f'split_counts.{os.getpid()}.tmp'
    frame.assign(original_ls=frame['n_ls'] if 'n_ls' in frame else 1).groupby(
        ['split', 'label']).agg(
            runs=('run_number', 'nunique'),
            observations=('ls_number', 'size'),
            original_ls=('original_ls', 'sum'),
        ).to_csv(tmp)
    tmp.replace(destination / 'split_counts.csv')


def save_built_dataset(dataset, destination, *, sig, years, selection_sha256):
    """Persist one LS-mode dataset (frame, histograms, metadata) atomically."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frame = dataset['frame']

    frame_tmp = destination / f'ls_splits.{os.getpid()}.tmp'
    frame.to_parquet(frame_tmp, index=False)
    frame_tmp.replace(destination / 'ls_splits.parquet')
    _write_split_counts(frame, destination)

    arrays = {
        'totals': np.asarray(dataset['totals']),
        'root_entries': np.asarray(dataset['root_entries']),
        'features': np.asarray(dataset['features']),
    }
    for i, hist in enumerate(dataset['histograms']):
        arrays[f'hist_{i}'] = np.asarray(hist)
    npz_tmp = destination / f'tensors.{os.getpid()}.tmp.npz'
    np.savez(npz_tmp, **arrays)
    npz_tmp.replace(destination / 'tensors.npz')

    meta = dict(
        schema_version=SCHEMA_VERSION,
        source_signature=sig,
        years=sorted(set(int(y) for y in years)),
        ls_mode=grouping_scope(dataset.get('ls_grouping')),
        campaign=dataset['campaign'],
        me_names=list(dataset['me_names']),
        axes=_serialize_axes(dataset['axes']),
        quality_sources=dataset['quality_sources'],
        excluded_dcs_ls=int(dataset.get('excluded_dcs_ls', 0)),
        excluded_mask_ls=int(dataset.get('excluded_mask_ls', 0)),
        excluded_zero_eta_ls=int(dataset.get('excluded_zero_eta_ls', 0)),
        excluded_missing_oms_ls=int(dataset.get('excluded_missing_oms_ls', 0)),
        run_split=dataset['run_split'],
        split_policy=dataset['split_policy'],
        pu_coverage=dataset['pu_coverage'],
        common_test_runs=dataset['common_test_runs'],
        ls_grouping=dataset.get('ls_grouping'),
        grouping_summary=dataset.get('grouping_summary'),
        validation_roles=dataset.get('validation_roles'),
        data_fingerprint=fingerprint(dataset),
        selection_source_sha256=selection_sha256,
        frame_dtypes={col: str(dtype) for col, dtype in frame.dtypes.items()},
    )
    meta_tmp = destination / f'metadata.{os.getpid()}.tmp'
    meta_tmp.write_text(json.dumps(meta, indent=2) + '\n')
    meta_tmp.replace(destination / 'metadata.json')


def built_dataset_ready(ls_mode, *, root=DIALS, years=DEFAULT_YEARS,
                        campaign=DEFAULT_CAMPAIGN, output_root=DATASET_OUT):
    """Return True iff the cached built dataset matches current sources and config."""
    folder = Path(output_root) / ls_mode
    meta_path = folder / 'metadata.json'
    if not all((folder / name).is_file() for name in ('metadata.json', 'ls_splits.parquet', 'tensors.npz')):
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    expected = source_signature(root, years=years, campaign=campaign, prompt_reco=True)
    return (meta.get('schema_version') == SCHEMA_VERSION
            and meta.get('campaign') == campaign
            and meta.get('ls_mode') == ls_mode
            and meta.get('source_signature') == expected)


def load_built_dataset(ls_mode, *, root=DIALS, years=DEFAULT_YEARS,
                       campaign=DEFAULT_CAMPAIGN, output_root=DATASET_OUT,
                       verify_source=True):
    """Load a pre-built dataset from output/02_dataset/{ls_mode}/."""
    if ls_mode not in LS_MODES:
        raise ValueError(f'Unknown LS mode: {ls_mode}')
    folder = Path(output_root) / ls_mode
    required = ('metadata.json', 'ls_splits.parquet', 'tensors.npz')
    if not all((folder / name).is_file() for name in required):
        raise FileNotFoundError(
            f'Built dataset missing: {folder}; run bash scripts/dataset.sh first')
    meta = json.loads((folder / 'metadata.json').read_text())
    if meta.get('schema_version') != SCHEMA_VERSION or meta.get('ls_mode') != ls_mode:
        raise ValueError(f'Incompatible built dataset schema in {folder}; rerun bash scripts/dataset.sh')
    if meta.get('campaign') != campaign:
        raise ValueError(f'Built dataset campaign {meta.get("campaign")} != {campaign}')
    if verify_source:
        expected = source_signature(root, years=years, campaign=campaign, prompt_reco=True)
        if meta.get('source_signature') != expected:
            raise ValueError(
                f'Built dataset {folder} is stale relative to current config/metadata/data; '
                f'rerun bash scripts/dataset.sh')

    frame = pd.read_parquet(folder / 'ls_splits.parquet')
    for col, dtype in (meta.get('frame_dtypes') or {}).items():
        if col in frame and str(frame[col].dtype) != dtype:
            frame[col] = frame[col].astype(dtype)

    n_mes = len(meta['me_names'])
    with np.load(folder / 'tensors.npz') as arrays:
        histograms = [arrays[f'hist_{i}'] for i in range(n_mes)]
        totals = arrays['totals']
        root_entries = arrays['root_entries']
        features = arrays['features']

    dataset = dict(
        frame=frame,
        histograms=histograms,
        totals=totals,
        root_entries=root_entries,
        axes=_deserialize_axes(meta['axes']),
        features=features,
        me_names=list(meta['me_names']),
        campaign=meta['campaign'],
        quality_sources=meta['quality_sources'],
        excluded_dcs_ls=meta['excluded_dcs_ls'],
        excluded_mask_ls=meta.get('excluded_mask_ls', 0),
        excluded_zero_eta_ls=meta['excluded_zero_eta_ls'],
        excluded_missing_oms_ls=meta['excluded_missing_oms_ls'],
        run_split=meta['run_split'],
        split_policy=meta['split_policy'],
        pu_coverage=meta['pu_coverage'],
        common_test_runs=meta['common_test_runs'],
        selection_source_sha256=meta['selection_source_sha256'],
    )
    if meta.get('ls_grouping') is not None:
        dataset['ls_grouping'] = meta['ls_grouping']
        dataset['grouping_summary'] = meta['grouping_summary']
    if meta.get('validation_roles') is not None:
        dataset['validation_roles'] = meta['validation_roles']
    print(f'Loaded built dataset: {folder} ({len(frame):,} observations)', flush=True)
    return dataset


def build_datasets(*, root=DIALS, years=DEFAULT_YEARS, campaign=DEFAULT_CAMPAIGN,
                   modes=LS_MODES, output_root=DATASET_OUT, force=False):
    """Build and cache both native and 1 pb^-1 grouped datasets in a single load pass."""
    years = sorted(set(int(y) for y in years))
    modes = tuple(modes)
    sig = source_signature(root, years=years, campaign=campaign, prompt_reco=True)
    if not force and all(built_dataset_ready(mode, root=root, years=years,
                                             campaign=campaign, output_root=output_root)
                         for mode in modes):
        print(f'Compatible built datasets preserved: {output_root} ({", ".join(modes)})', flush=True)
        return

    native = load_dataset(root, split=True, years=years, quality_split=True, campaign=campaign)
    selection_sha256 = selection_source_fingerprint(native)

    if 'ls_no_group' in modes:
        save_built_dataset(native, Path(output_root) / 'ls_no_group',
                           sig=sig, years=years, selection_sha256=selection_sha256)
        print(f'Saved built dataset: {Path(output_root) / "ls_no_group"} ({len(native["frame"]):,} LS)', flush=True)

    if 'ls_group_1pb' in modes:
        grouped = group_lumisections(native, min_recorded_lumi=1.)
        save_built_dataset(grouped, Path(output_root) / 'ls_group_1pb',
                           sig=sig, years=years, selection_sha256=selection_sha256)
        print(f'Saved built dataset: {Path(output_root) / "ls_group_1pb"} ({len(grouped["frame"]):,} groups)', flush=True)


def load_dataset_for_mode(ls_mode, *, root=DIALS, years=DEFAULT_YEARS,
                          campaign=DEFAULT_CAMPAIGN, output_root=DATASET_OUT):
    """Load cached built dataset for ls_mode when fresh; otherwise build in memory."""
    if ls_mode not in LS_MODES:
        raise ValueError(f'Unknown LS mode: {ls_mode}')
    years = DEFAULT_YEARS if years is None else tuple(sorted(set(int(y) for y in years)))
    if (Path(root).resolve() == DIALS.resolve()
            and built_dataset_ready(ls_mode, root=root, years=years,
                                    campaign=campaign, output_root=output_root)):
        return load_built_dataset(ls_mode, root=root, years=years,
                                  campaign=campaign, output_root=output_root,
                                  verify_source=False)
    native = load_dataset(root, split=True, years=list(years), quality_split=True, campaign=campaign)
    selection_sha256 = selection_source_fingerprint(native)
    native['selection_source_sha256'] = selection_sha256
    if ls_mode == 'ls_group_1pb':
        grouped = group_lumisections(native, min_recorded_lumi=1.)
        grouped['selection_source_sha256'] = selection_sha256
        return grouped
    return native


def load_dataset_for_checkpoint(saved, *, data=DIALS, years=None, prompt_reco=False,
                                output_root=DATASET_OUT):
    """Reuse the built dataset for a matching frozen checkpoint; else replay from raw DIALS."""
    from src.dataset.grouping import replay_grouping

    mode = grouping_scope(saved.get('ls_grouping'))
    campaign = saved['campaign']
    if (prompt_reco and years is not None
            and Path(data).resolve() == DIALS.resolve()
            and built_dataset_ready(mode, root=data, years=years,
                                    campaign=campaign, output_root=output_root)):
        candidate = load_built_dataset(mode, root=data, years=years,
                                       campaign=campaign, output_root=output_root,
                                       verify_source=False)
        if (candidate['run_split'] == saved['run_split']
                and candidate['split_policy'] == saved['split_policy']
                and candidate.get('ls_grouping') == saved.get('ls_grouping')):
            return candidate
    dataset = load_dataset(Path(data), split=False, years=years,
                           prompt_reco=prompt_reco, campaign=campaign)
    dataset = apply_quality_splits(dataset, saved['run_split'],
                                   policy=saved['split_policy'], campaign=campaign)
    if saved.get('campaign'):
        dataset['campaign'] = saved['campaign']
    if saved.get('ls_grouping'):
        dataset = replay_grouping(dataset, saved['ls_grouping'])
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DIALS)
    parser.add_argument('--years', type=int, nargs='+', default=list(DEFAULT_YEARS))
    parser.add_argument('--campaign', choices=CAMPAIGNS, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--ls-modes', nargs='+', choices=LS_MODES, default=list(LS_MODES))
    parser.add_argument('--output', type=Path, default=DATASET_OUT)
    parser.add_argument('--force', action='store_true', help='Rebuild even if cache matches current sources')
    args = parser.parse_args()
    build_datasets(root=args.data, years=args.years, campaign=args.campaign,
                   modes=args.ls_modes, output_root=args.output, force=args.force)


if __name__ == '__main__':
    main()
