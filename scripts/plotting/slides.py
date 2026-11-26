"""Make the dataset-coverage and LS-quality figures for the status slides."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
import mplhep as hep
import numpy as np
import pandas as pd

from scripts.models.config import OUT


def save(fig, name):
    folder = OUT / 'plots' / 'slides'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{name}.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def dataset_coverage(frame):
    year = frame.dataset.str.extract(r'/Run(20\d\d)', expand=False).astype(int)
    counts = frame.assign(year=year).groupby('year').agg(
        runs=('run_number', 'nunique'), ls=('ls_number', 'size')).sort_index()
    fig, ax = plt.subplots(figsize=(12, 7), layout='constrained')
    positions = np.arange(len(counts))
    ax.bar(positions, counts.ls, width=.62,
           color=['#4c78a8' if year == 2025 else '#009e73' for year in counts.index])
    for x, row in zip(positions, counts.itertuples()):
        ax.annotate(f'{row.ls:,} LS\n{row.runs:,} runs', (x, row.ls),
                    xytext=(0, 8), textcoords='offset points', ha='center', va='bottom')
    ax.set(xticks=positions, xticklabels=counts.index, xlabel='Year', ylabel='Cached LS',
           ylim=(0, counts.ls.max()*1.45))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.legend(handles=[Patch(color='#4c78a8', label='Previous'),
                       Patch(color='#009e73', label='Added')], loc='upper right')
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None, rlabel='Muon0')
    save(fig, 'dataset_coverage')
    print(counts.to_string())


def quality_selection(frame):
    # This run has a DCS transition inside an RR-Muon-GOOD interval.
    selected = frame.loc[frame.run_number.eq(402472) & frame.ls_number.between(1, 501)].sort_values('ls_number')
    np.testing.assert_array_equal(selected.ls_number, np.arange(1, 502))
    rr_good = selected.rr_muon_status.eq('GOOD').to_numpy()
    dcs_pass = selected.dcs_pass.to_numpy(dtype=bool)
    eligible = rr_good & dcs_pass
    np.testing.assert_array_equal(eligible, selected.rr_dcs_pass)
    assert selected.loc[eligible, 'split'].eq('validation').all()
    assert selected.loc[~eligible, 'split'].eq('test').all()

    fig, ax = plt.subplots(figsize=(13, 6), layout='constrained')
    ls = selected.ls_number.to_numpy()
    rows = [('RR Muon', rr_good, 'GOOD', 'Not GOOD'),
            ('DCS-only JSON', dcs_pass, 'Pass', 'Fail'),
            ('Selection', eligible, 'Validation', 'Test')]
    for y, (_, values, passed, failed) in zip((2, 1, 0), rows):
        boundaries = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
        for first, stop in zip(boundaries[:-1], boundaries[1:]):
            left, right = ls[first]-.5, ls[stop-1]+.5
            ax.broken_barh([(left, right-left)], (y-.30, .60),
                           facecolors='#27834b' if values[first] else '#c43c3c')
            if right-left >= 80:
                ax.text((left+right)/2, y, passed if values[first] else failed,
                        ha='center', va='center', color='white')
    ax.set(xlabel='Lumisection', xlim=(.5, 501.5), ylim=(-.55, 2.75),
           yticks=(2, 1, 0), yticklabels=[row[0] for row in rows],
           xticks=(1, 44, 197, 300, 400, 501))
    ax.tick_params(axis='y', which='both', length=0, right=False)
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel='Run 402472, 2026B')
    save(fig, 'ls_quality_selection')


def main():
    frame = pd.read_parquet(
        OUT / 'dataset' / '02_json_dcs_rr_muon' / 'ls_no_group' / 'ls_splits.parquet',
        columns=['dataset', 'run_number', 'ls_number', 'eta_entries',
                 'rr_muon_status', 'dcs_pass', 'rr_dcs_pass', 'split'])
    assert not frame.duplicated(['run_number', 'ls_number']).any()
    assert frame.eta_entries.gt(0).all()
    hep.style.use('CMS')
    dataset_coverage(frame)
    quality_selection(frame)


if __name__ == '__main__':
    main()
