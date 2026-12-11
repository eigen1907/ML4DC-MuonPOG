"""Plot cached luminosity, pile-up and Global Muon entries per LS and per run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import mplhep as hep
import numpy as np
import pandas as pd

from src.config import OMS_DATA, PLOTS_DATASET_OUT, PREDICT_OUT, TWO_FEATURE_AE


LUMI_FIELD = 'recorded_lumi_per_lumisection'


def period_labels(frame):
    """Separate 2026C while retaining the other years as single samples."""
    labels = frame.year.astype(str).mask(frame.year.eq(2026), '2026 (other)')
    return labels.mask(frame.era.eq('2026C'), '2026C')


def plot_distribution(frame, unit, output):
    values = frame[LUMI_FIELD].to_numpy(dtype=float)
    maximum = max(float(values.max())*1.02, .01)
    # Run totals span orders of magnitude. A short linear region retains zeros.
    bins = (np.r_[0., np.geomspace(.01, max(maximum, 7.1), 81)] if unit == 'Run'
            else np.linspace(0, maximum, 101))
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    years = sorted(frame.year.unique())
    periods = period_labels(frame)
    for period in sorted(periods.unique()):
        selected = frame.loc[periods.eq(period), LUMI_FIELD]
        ax.hist(selected, bins=bins, histtype='step', linewidth=2,
                label=f'{period} ({len(selected):,})')
        print(f'{period} recorded luminosity/{unit}: count={len(selected):,}, '
              f'zeros={selected.eq(0).sum():,}, median={selected.median():.6g}, '
              f'mean={selected.mean():.6g} pb^-1', flush=True)
    ax.set(xlabel=f'Recorded luminosity / {unit} [pb$^{{-1}}$]',
           ylabel='Runs' if unit == 'Run' else 'LS',
           xlim=(bins[0], bins[-1]))
    ax.set_ylim(bottom=0)
    if unit == 'Run':
        ax.axvline(1, color='black', linestyle=':', linewidth=1.4, label='1 pb$^{-1}$')
        ax.set_xscale('symlog', linthresh=.01)
        ax.axvline(7, color='black', linestyle='--', linewidth=1.2, label='7 pb$^{-1}$')
    ax.legend(loc='upper left')
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel=f'{years[0]}–{years[-1]}')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}', flush=True)


def plot_glbmuon(frame, unit, output):
    """Count ROOT entries in the Global Muon eta ME, not collision events."""
    entries = frame.eta_entries.to_numpy()
    if not np.isfinite(entries).all() or (entries < 0).any() or (entries != np.floor(entries)).any():
        raise ValueError('Expected nonnegative integer Global Muon eta entries')
    maximum = max(1, int(entries.max()))
    bins = np.unique(np.r_[-.5, np.rint(np.geomspace(1, maximum + 1, 81)) - .5])
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    years = sorted(frame.year.unique())
    periods = period_labels(frame)
    for period in sorted(periods.unique()):
        selected = frame.loc[periods.eq(period), 'eta_entries']
        counts, _, _ = ax.hist(selected, bins=bins, histtype='step', linewidth=2,
                               label=f'{period} ({len(selected):,})')
        if int(counts.sum()) != len(selected):
            raise AssertionError('Histogram bins omitted Global Muon entries')
        print(f'{period} Global Muon entries/{unit}: count={len(selected):,}, '
              f'median={selected.median():,.1f}, sum={int(selected.sum()):,}', flush=True)
    ax.set(xlabel=f'Global Muon entries / {unit}', ylabel='Runs' if unit == 'Run' else 'LS',
           xlim=(bins[0], bins[-1]))
    ax.set_xscale('symlog', linthresh=1)
    ax.set_ylim(bottom=0)
    ax.axvline(1000, color='black', linestyle='--', linewidth=1.2, label='1,000 entries')
    ax.legend(loc='upper left')
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel=f'{years[0]}–{years[-1]}')
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}', flush=True)


def plot_pileup(frame, unit, output):
    """Plot OMS LS pile-up or the recorded-luminosity-weighted run mean."""
    values = frame.pileup.to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected nonempty finite nonnegative pile-up values')
    bins = np.linspace(0, max(1., float(values.max())*1.02), 101)
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    periods = period_labels(frame)
    for period in sorted(periods.unique()):
        selected = frame.loc[periods.eq(period), 'pileup']
        counts, _, _ = ax.hist(selected, bins=bins, histtype='step', linewidth=2,
                               label=f'{period} ({len(selected):,})')
        if int(counts.sum()) != len(selected):
            raise AssertionError('Histogram bins omitted pile-up values')
        print(f'{period} pile-up/{unit}: count={len(selected):,}, '
              f'median={selected.median():.3g}, mean={selected.mean():.3g}', flush=True)
    ax.set(xlabel='Pile-up', ylabel='Runs' if unit == 'Run' else 'LS',
           xlim=(bins[0], bins[-1]), ylim=(0, None))
    ax.legend(loc='upper right')
    years = sorted(frame.year.unique())
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel=f'{years[0]}–{years[-1]}')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}', flush=True)


def plot_lumi_pileup(frame, output):
    """Compare LS luminosity and pile-up with shared bins and a shared count scale."""
    values = frame[[LUMI_FIELD, 'pileup']].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected finite nonnegative LS luminosity and pile-up')
    xbins = np.linspace(0, max(.01, values[:, 0].max()*1.02), 101)
    ybins = np.linspace(0, max(1., values[:, 1].max()*1.02), 101)
    periods = period_labels(frame)
    histograms = []
    for period in sorted(periods.unique()):
        selected = values[periods.eq(period)]
        counts, _, _ = np.histogram2d(*selected.T, bins=(xbins, ybins))
        if int(counts.sum()) != len(selected):
            raise AssertionError('2D histogram bins omitted LS')
        histograms.append((period, len(selected), counts))
    norm = LogNorm(vmin=1, vmax=max(2., max(counts.max() for _, _, counts in histograms)))
    rows = (len(histograms)+1)//2
    fig, axes = plt.subplots(rows, 2, figsize=(16, 6*rows), sharex=True, sharey=True,
                             squeeze=False, layout='constrained')
    for ax, (period, size, counts) in zip(axes.flat, histograms):
        artist = ax.pcolormesh(xbins, ybins, np.ma.masked_equal(counts.T, 0),
                               cmap='viridis', norm=norm, rasterized=True)
        ax.text(.96, .96, f'{period} ({size:,})', transform=ax.transAxes,
                ha='right', va='top', bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
        ax.set(xlim=(xbins[0], xbins[-1]), ylim=(ybins[0], ybins[-1]))
    for ax in axes.flat[len(histograms):]:
        ax.set_visible(False)
    fig.supxlabel('Recorded luminosity / LS [pb$^{-1}$]')
    fig.supylabel('Pile-up')
    fig.colorbar(artist, ax=axes, label='LS')
    hep.cms.label(ax=axes.flat[0], text='Work in Progress', data=True, com=None, rlabel='')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=PREDICT_OUT/'ls_no_group'/TWO_FEATURE_AE,
                        help='Ungrouped prediction directory defining the original LS sample')
    args = parser.parse_args()
    path = args.input/'scores.parquet'
    frame = pd.read_parquet(path)
    if 'n_ls' in frame and not frame.n_ls.eq(1).all():
        raise ValueError('Use ls_no_group predictions for a per-LS distribution')
    frame = frame[['run_number', 'ls_number', 'era', 'eta_entries']].copy()
    keys = ['run_number', 'ls_number']
    if frame.empty or frame.duplicated(keys).any():
        raise ValueError('Expected a nonempty sample of unique original run/LS pairs')
    frame['year'] = frame.era.str[:4].astype(int)
    metadata = []
    for year in sorted(frame.year.unique()):
        raw = json.loads((OMS_DATA/f'{year}.json').read_text())
        table = pd.DataFrame(raw['lumisections']).rename(columns={'lumisection_number': 'ls_number'})
        metadata.append(table[keys + [LUMI_FIELD, 'pileup']].assign(year=year))
    metadata = pd.concat(metadata, ignore_index=True)
    lumi_raw = metadata[LUMI_FIELD].to_numpy(dtype=float)
    pu_raw = metadata['pileup'].to_numpy(dtype=float)
    valid_oms = np.isfinite(lumi_raw) & (lumi_raw >= 0) & np.isfinite(pu_raw) & (pu_raw >= 0)
    if (~valid_oms).any():
        metadata = metadata.loc[valid_oms].copy()
    frame = frame.merge(metadata.drop(columns='year'), on=keys, how='left',
                        validate='one_to_one', indicator=True)
    if not frame._merge.eq('both').all():
        raise ValueError(f'OMS metadata missing for {frame._merge.eq("left_only").sum():,} LS')
    values = frame[LUMI_FIELD].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected finite nonnegative per-LS luminosity values')

    # OMS values are integrated luminosities in pb^-1; do not multiply by LS duration.
    hep.style.use('CMS')
    folder = PLOTS_DATASET_OUT/'luminosity'
    plot_distribution(frame, 'LS', folder/'luminosity_ls.png')
    # Use every OMS LS in each selected run, including LS excluded from ML.
    eras = frame[['run_number', 'era']].drop_duplicates()
    if eras.run_number.duplicated().any():
        raise ValueError('A run cannot belong to multiple eras')
    selected = metadata.merge(eras, on='run_number', how='inner', validate='many_to_one')
    runs = selected.groupby(['year', 'era', 'run_number'], as_index=False)[LUMI_FIELD].sum()
    if len(runs) != frame.run_number.nunique():
        raise ValueError('Expected one OMS luminosity total per selected run')
    np.testing.assert_allclose(runs[LUMI_FIELD].sum(), selected[LUMI_FIELD].sum())
    plot_distribution(runs, 'Run', folder/'luminosity_run.png')
    plot_glbmuon(frame, 'LS', folder/'glbmuon_ls.png')
    muon_runs = frame.groupby(['year', 'era', 'run_number'], as_index=False).eta_entries.sum()
    if int(muon_runs.eta_entries.sum()) != int(frame.eta_entries.sum()):
        raise AssertionError('Global Muon run sums do not conserve LS entries')
    plot_glbmuon(muon_runs, 'Run', folder/'glbmuon_run.png')
    plot_pileup(frame, 'LS', folder/'pileup_ls.png')
    plot_lumi_pileup(frame, folder/'lumi_pu_ls.png')
    pileup = selected.pileup.to_numpy(dtype=float)
    if not np.isfinite(pileup).all() or (pileup < 0).any():
        raise ValueError('Expected finite nonnegative OMS pile-up values')
    weighted = selected.assign(weighted_pileup=selected.pileup*selected[LUMI_FIELD])
    pileup_runs = weighted.groupby(['year', 'era', 'run_number'], as_index=False)[
        [LUMI_FIELD, 'weighted_pileup']].sum()
    missing = pileup_runs[LUMI_FIELD].eq(0)
    if missing.any():
        print(f'Omitted {missing.sum()} runs with zero recorded luminosity from run pile-up', flush=True)
    pileup_runs = pileup_runs.loc[~missing].copy()
    pileup_runs['pileup'] = pileup_runs.weighted_pileup/pileup_runs[LUMI_FIELD]
    plot_pileup(pileup_runs, 'Run', folder/'pileup_run.png')
    print(f'OMS matched all {len(frame):,} model LS; run totals include '
          f'all {len(selected):,} cached OMS LS in {len(runs):,} selected runs', flush=True)


if __name__ == '__main__':
    main()
