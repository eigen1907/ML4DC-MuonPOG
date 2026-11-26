"""Inspect operating-condition coverage without changing data splits or models."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
import torch

from scripts.models.config import (DEFAULT_CAMPAIGN, GMM_DEVIANCE, GMM_ME_NORM_DEVIANCE,
                                   IDS, OUT, dials_folder)
from scripts.data.grouping import recorded_pileup
from scripts.plotting.scores import inside_legend, save, scatter_legend


PT_ME = 'Muons__MuonRecoAnalyzer__GlbMuon_Glb_pt'
ROLES = {'train': ('Train', '#0072b2'), 'validation': ('Validation', '#009e73'),
         'complexity_fit': ('Complexity fitting', '#d55e00'),
         'complexity_evaluate': ('Complexity evaluation', '#cc79a7')}


def diagnostic_pileup(frame):
    """Use direct OMS PU for a native LS whose recorded luminosity is zero."""
    pileup = recorded_pileup(frame)
    source = pd.Series('recorded-luminosity weighted', index=frame.index)
    native_zero = pileup.isna() & frame.n_ls.eq(1) & frame.recorded_lumi_pb.eq(0)
    if native_zero.any():
        selected = frame.loc[native_zero]
        lookup = {}
        for year in selected.era.str[:4].unique():
            raw = json.loads((Path('data/oms')/f'{year}.json').read_text())['lumisections']
            wanted = set(zip(selected.run_number, selected.ls_number))
            for row in raw:
                key = (row['run_number'], row['lumisection_number'])
                if key in wanted:
                    lookup[key] = row.get('pileup')
        values = pd.Series([lookup.get((int(row.run_number), int(row.ls_number)), np.nan)
                            for row in selected.itertuples()], index=selected.index, dtype=float)
        pileup.loc[selected.index] = values
        source.loc[selected.index] = 'OMS LS; zero recorded luminosity'
    return pd.DataFrame({'pileup': pileup, 'pileup_source': source})


def pt_moments(frame):
    """Sum cached native bins, then calculate their count-weighted moments."""
    result = pd.DataFrame(index=frame.index, columns=['pt_native_count', 'pt_mean', 'pt_std'], dtype=float)
    for (dataset, run), group in frame.groupby(['dataset', 'run_number'], sort=False):
        table = pd.read_parquet(dials_folder(dataset, run)/(PT_ME+'.parquet'),
            columns=['ls_number', 'data', 'x_min', 'x_max', 'x_bin']).sort_values('ls_number')
        sections = table.ls_number.to_numpy(int)
        if table.ls_number.duplicated().any() or not np.all(np.diff(sections) > 0):
            raise ValueError('Expected unique ordered native pT lumisections')
        counts = np.stack(table.data.to_numpy())
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError('Expected finite nonnegative native pT counts')
        if table[['x_min', 'x_max', 'x_bin']].nunique().ne(1).any():
            raise ValueError('Native pT binning changes within a run')
        axis = table.iloc[0]
        if counts.shape[1] != int(axis.x_bin) or not axis.x_max > axis.x_min:
            raise ValueError('Stored pT bins differ from their axis')
        edges = np.linspace(axis.x_min, axis.x_max, counts.shape[1]+1)
        centers = (edges[:-1]+edges[1:])/2
        totals = counts.sum(1, dtype=np.float64)
        moments = np.column_stack((totals, counts@centers, counts@(centers*centers)))
        cumulative = np.vstack((np.zeros((1, 3)), moments.cumsum(0)))
        first = np.searchsorted(sections, group.ls_number.to_numpy(int))
        stop = np.searchsorted(sections, group.ls_end.to_numpy(int), side='right')
        expected = group.n_ls.to_numpy(int)
        if ((stop-first != expected).any() or (first >= len(sections)).any()
                or not np.array_equal(sections[first], group.ls_number)
                or not np.array_equal(sections[stop-1], group.ls_end)):
            raise ValueError('Cached pT coverage differs from the retained LS groups')
        summed = cumulative[stop]-cumulative[first]
        # Independently check a native group from every dataset/run read.
        np.testing.assert_allclose(summed[0, 0], counts[first[0]:stop[0]].sum(dtype=np.float64))
        n = summed[:, 0]
        mean = np.divide(summed[:, 1], n, out=np.full(len(n), np.nan), where=n > 0)
        second = np.divide(summed[:, 2], n, out=np.full(len(n), np.nan), where=n > 0)
        std = np.sqrt(np.maximum(second-mean*mean, 0))
        if ((mean[n > 0] < centers[0]) | (mean[n > 0] > centers[-1])).any():
            raise ValueError('A native pT mean lies outside its histogram range')
        result.loc[group.index] = np.column_stack((n, mean, std))
    result['pt_native_count'] = result.pt_native_count.astype('int64')
    return result


def coverage_table(frame, native, saved):
    """Count independent runs and observations for each dataset role."""
    rows = []
    from scripts.data.dials import PU_EDGES, PU_BIN_LABELS

    for role, label in (('train', 'Train'), ('validation', 'Validation'),
                        ('complexity_fit', 'Complexity fitting'),
                        ('complexity_evaluate', 'Complexity evaluation')):
        selected = frame.loc[frame.split.eq(role)]
        original = native.loc[native.split.eq(role)] if native is not None else None
        declared = len(saved['run_split'][role])

        def record(part, level, era='All', pu_bin='All'):
            return dict(level=level, role=label, era=era, pu_bin=pu_bin,
                declared_runs=declared if level == 'total' else None,
                native_runs=original.run_number.nunique() if level == 'total' and original is not None else None,
                native_ls=len(original) if level == 'total' and original is not None else None,
                retained_runs=part.run_number.nunique(), observations=len(part),
                retained_ls=int(part.n_ls.sum()),
                recorded_lumi_pb=float(part.recorded_lumi_pb.sum()),
                pileup_min=float(part.pileup.min()) if len(part) else None,
                pileup_max=float(part.pileup.max()) if len(part) else None,
                eta_entries_median=float(part.eta_entries.median()) if len(part) else None,
                pt_mean_median=float(part.pt_mean.median()) if len(part) else None)

        rows.append(record(selected, 'total'))
        bins = pd.cut(selected.pileup, PU_EDGES, labels=PU_BIN_LABELS, right=False)
        for pu_bin in PU_BIN_LABELS:
            rows.append(record(selected.loc[bins.eq(pu_bin)], 'pu_bin', pu_bin=pu_bin))
        for era in sorted(selected.era.unique()):
            for pu_bin in PU_BIN_LABELS:
                rows.append(record(selected.loc[selected.era.eq(era) & bins.eq(pu_bin)],
                                   'era_pu_bin', era=era, pu_bin=pu_bin))
    return pd.DataFrame(rows)


def pu_comparison(current, baseline):
    """Compare condition coverage, without consulting ME contents or alarm scores."""
    from scripts.data.dials import PU_EDGES, PU_BIN_LABELS

    records = []
    for name, frame in (('Baseline', baseline), ('Current', current)):
        frame = frame.loc[frame.split.isin(ROLES)]
        bins = pd.cut(frame.pileup, PU_EDGES, labels=PU_BIN_LABELS, right=False)
        if bins.isna().any():
            raise ValueError('PU coverage requires finite nonnegative OMS pile-up')
        for role, (label, _) in ROLES.items():
            for pu_bin in PU_BIN_LABELS:
                selected = frame.loc[frame.split.eq(role) & bins.eq(pu_bin)]
                records.append(dict(source=name, role=label, pu_bin=pu_bin,
                    runs=int(selected.run_number.nunique()), observations=len(selected),
                    original_ls=int(selected.n_ls.sum()),
                    recorded_lumi_pb=float(selected.recorded_lumi_pb.sum())))
    return pd.DataFrame(records)


def plot_pu_comparison(table, destination):
    from scripts.data.dials import PU_EDGES, PU_BIN_LABELS

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout='constrained')
    labels = ([f'<{PU_EDGES[1]:g}']
              + [f'{a:g}–{b:g}' for a, b in zip(PU_EDGES[1:-2], PU_EDGES[2:-1])]
              + [f'≥{PU_EDGES[-2]:g}'])
    series = (('Baseline', 'Train', 'Baseline Train'),
              ('Current', 'Train', 'Current Train'),
              ('Current', 'Validation', 'Current Validation'))
    for ax, field, ylabel in zip(axes, ('observations', 'recorded_lumi_pb'),
                                ('Observation fraction', 'Recorded luminosity fraction')):
        for index, (source, role, label) in enumerate(series):
            rows = table.loc[table.source.eq(source) & table.role.eq(role)].set_index('pu_bin')
            values = rows.reindex(PU_BIN_LABELS)[field].to_numpy(float)
            total = values.sum()
            ax.bar(np.arange(len(labels)) + (index-1)*.25,
                   values/total if total else values, width=.25, label=label)
        ax.set(xlabel='PU', ylabel=ylabel)
        ax.set_xticks(np.arange(len(labels)), labels)
        inside_legend(ax, scatter=False)
    hep.cms.label(ax=axes[0], text='Work in Progress', data=True, com=None, rlabel='')
    save(fig, destination/'pu_comparison.png')


def plot_coverage(frame, output):
    """Use shared limits so rare conditions remain comparable across roles."""
    hep.style.use('CMS')
    pu_max = max(10, float(frame.pileup.max())*1.05)
    for field, ylabel, name, zoom in (
            ('eta_entries', 'Global Muon entries', 'pileup_entries.png', False),
            ('pt_mean', r'Mean $p_T$ [GeV]', 'pileup_pt.png', True)):
        zoom = zoom and np.isfinite(frame.loc[frame.pileup.le(10), field]).any()
        fig, axes = plt.subplots(2 if zoom else 1, len(ROLES), figsize=(21, 10 if zoom else 6),
                                 sharex='row', sharey='row', squeeze=False, layout='constrained')
        for row, low_pu in enumerate((False, True) if zoom else (False,)):
            visible = frame.loc[frame.pileup.le(10)] if low_pu else frame
            values = visible[field].to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError('No finite coverage observations to plot')
            span = max(float(np.ptp(values)), .2)
            for ax, (role, (label, color)) in zip(axes[row], ROLES.items()):
                selected = visible.loc[visible.split.eq(role)]
                ax.scatter(selected.pileup, selected[field], s=10, alpha=.75, linewidths=0,
                           color=color, rasterized=True, label=label)
                ax.set(xlabel='Pile-up', xlim=(0, 10 if low_pu else pu_max))
                if field == 'eta_entries':
                    ax.set_yscale('log')
                    ax.set_ylim(values.min()/1.3, values.max()*1.3)
                else:
                    ax.set_ylim(values.min()-.1*span, values.max()+.15*span)
                scatter_legend(ax, loc='lower right' if low_pu else 'upper right')
                if low_pu:
                    ax.text(.03, .95, 'PU ≤ 10', transform=ax.transAxes, va='top')
            axes[row, 0].set_ylabel(ylabel)
        hep.cms.label(ax=axes[0, 0], text='Work in Progress', data=True, com=None, rlabel='')
        save(fig, output/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
        default=OUT/'dataset'/DEFAULT_CAMPAIGN/'ls_group_1pb')
    args = parser.parse_args()
    relative = args.input.resolve().relative_to((OUT/'dataset').resolve())
    checkpoints = [OUT/'model'/relative/name/'model.pt'
                   for name in (GMM_ME_NORM_DEVIANCE, GMM_DEVIANCE)]
    checkpoint = next((path for path in checkpoints if path.is_file()), checkpoints[0])
    native_path = args.input.parent/'ls_no_group/ls_splits.parquet'
    paths = (args.input/'ls_splits.parquet', checkpoint)
    if native_path.is_file() and native_path != paths[0]:
        paths += (native_path,)
    protected = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    native = pd.read_parquet(native_path) if native_path.is_file() else None
    frame = pd.read_parquet(paths[0])
    frame = frame.loc[frame.split.isin(ROLES)].copy().reset_index(drop=True)
    if frame.empty or frame.duplicated(IDS).any() or not frame.campaign_pass.all():
        raise ValueError('Expected unique campaign-qualified fitting/evaluation observations')
    for year in frame.era.str[:4].unique():
        path = Path('data/oms')/f'{year}.json'
        protected[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not {'n_ls', 'ls_end', 'recorded_lumi_pb'}.issubset(frame):
        from scripts.data.grouping import _recorded_luminosity

        if saved.get('ls_grouping'):
            raise ValueError('Grouped coverage needs the exact saved LS intervals')
        frame = frame.assign(n_ls=1, ls_end=frame.ls_number,
                             recorded_lumi_pb=_recorded_luminosity(frame))
    frame = frame.join(diagnostic_pileup(frame))
    if not np.isfinite(frame.pileup).all() or (frame.pileup < 0).any():
        raise ValueError('Every retained group needs finite nonnegative recorded-weighted pile-up')
    frame = frame.join(pt_moments(frame))
    columns = [*IDS, 'ls_end', 'n_ls', 'era', 'split',
               'pileup', 'pileup_source', 'recorded_lumi_pb', 'eta_entries', 'pt_native_count', 'pt_mean', 'pt_std']
    destination = OUT/'dataset'/relative/'coverage'
    output = OUT/'plots'/relative/'coverage'
    destination.mkdir(parents=True, exist_ok=True)
    frame[columns].to_csv(destination/'observations.csv', index=False)
    summary = coverage_table(frame, native, saved)
    summary.to_csv(destination/'coverage.csv', index=False)
    plot_coverage(frame, output)
    if saved['campaign'] != DEFAULT_CAMPAIGN:
        baseline_path = OUT/'dataset'/DEFAULT_CAMPAIGN/relative.name/'ls_splits.parquet'
        if baseline_path.is_file():
            protected[baseline_path] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
            baseline = pd.read_parquet(baseline_path)
            baseline = baseline.loc[baseline.split.isin(ROLES)].copy()
            if not {'n_ls', 'ls_end', 'recorded_lumi_pb'}.issubset(baseline):
                from scripts.data.grouping import _recorded_luminosity

                baseline = baseline.assign(n_ls=1, ls_end=baseline.ls_number,
                                           recorded_lumi_pb=_recorded_luminosity(baseline))
            baseline = baseline.join(diagnostic_pileup(baseline))
            comparison = pu_comparison(frame, baseline)
            comparison.to_csv(destination/'pu_comparison.csv', index=False)
            plot_pu_comparison(comparison, output)
        else:
            print(f'Baseline PU coverage comparison deferred: {baseline_path}', flush=True)
    for path, digest in protected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Frozen source changed: {path}')
    (destination/'metadata.json').write_text(json.dumps(dict(
        source=str(args.input), observations=len(frame),
        pileup='Recorded-luminosity-weighted OMS PU; direct OMS PU for a single zero-recorded-luminosity LS',
        native_zero_recorded_lumi_oms_observations=int(
            frame.pileup_source.eq('OMS LS; zero recorded luminosity').sum()),
        entries='Global Muon eta ROOT entries summed over each saved group',
        pt_mean='Original GlbMuon_Glb_pt native-bin count-weighted mean; in-range bins only',
        sources_sha256={str(path): digest for path, digest in protected.items()},
        model_and_splits_unchanged=True), indent=2)+'\n')
    print(summary.loc[summary.level.eq('total')].to_string(index=False), flush=True)
    print(f'Saved {output}; source splits and checkpoint unchanged', flush=True)


if __name__ == '__main__':
    main()
