"""Make dataset, LS-quality and Gaussian-Prefit figures for the status slides."""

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


def gaussian_count_selection():
    """Redraw the completed held-out scan without fitting any candidate."""
    from scripts.models.complexity import CANDIDATES, choose_components
    from scripts.plotting.scores import ME_COLORS, ME_LABELS

    source = OUT / 'dataset' / '02_json_dcs_rr_muon' / 'complexity'
    summary = pd.read_csv(source / 'summary.csv')
    recomputed = choose_components(pd.read_csv(source / 'validation.csv'))
    pd.testing.assert_frame_equal(summary, recomputed, check_exact=False, rtol=1e-10)
    fig, ax = plt.subplots(figsize=(13, 8), layout='constrained')
    for stem, values in summary.groupby('me', sort=False):
        values = values.sort_values('K')
        np.testing.assert_array_equal(values.K, CANDIDATES)
        chosen = values.loc[values.chosen].iloc[0]
        suffix = stem.rsplit('__', 1)[-1]
        color = ME_COLORS[suffix]
        ax.errorbar(values.K, values.heldout_deviance_per_entry, yerr=values.se,
                    fmt='o-', capsize=3, color=color,
                    label=f'{ME_LABELS[suffix]} ({int(chosen.K)})')
        ax.scatter([chosen.K], [chosen.heldout_deviance_per_entry],
                   color=color, marker='*', s=700, zorder=4)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(CANDIDATES, [str(k) for k in CANDIDATES])
    # Display shorthand: values remain the equal-run mean of deviance / entry.
    ax.set(xlabel='Gaussians per ME', ylabel=r'$\langle\mathrm{Deviance}\rangle$',
           ylim=((summary.heldout_deviance_per_entry-summary.se).min()*.7,
                 (summary.heldout_deviance_per_entry+summary.se).max()*10))
    ax.margins(x=.07)
    ax.text(.025, .96, r'$\star$: selected count', transform=ax.transAxes, va='top')
    ax.legend(loc='upper right', ncol=2)
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel='Gaussian count selection')
    save(fig, 'prefit_gaussian_selection')


def prefit_features():
    """Show one real cached Prefit and its raw input parameters; never refit."""
    import json

    from matplotlib.colors import LinearSegmentedColormap
    from scripts.models.core import load_checkpoint
    from scripts.models.free_gaussian import component_parameters, decode_free, parameter_slices
    from scripts.plotting.components import (axis_label, cached_prefit_rows, load_histograms,
                                             observation_basis, smooth_gaussians)

    source = OUT / 'predict' / '02_json_dcs_rr_muon' / 'ls_group_1pb' / '03_ae_gmm_deviance'
    metadata = json.loads((source / 'metrics.json').read_text())
    _, saved, _ = load_checkpoint(source / metadata['checkpoint'])
    canonical = pd.read_parquet(source / 'scores.parquet')
    selected = canonical.loc[canonical.run_number.eq(397332) & canonical.split.eq('test')
                             & canonical.campaign_pass & ~canonical.flagged.fillna(False)].nlargest(1, 'eta_entries')
    if len(selected) != 1:
        raise ValueError('The saved high-statistics Good illustration is unavailable')
    row = selected.iloc[0]
    cache = cached_prefit_rows(saved, metadata, canonical, selected)
    dataset = load_histograms(saved, selected)
    parameters = component_parameters(cache['features'], saved['basis'], saved['settings']['max_scale'])
    decoded = decode_free(cache['features'], saved['basis'], saved['settings']['max_scale'])
    palette = LinearSegmentedColormap.from_list('prefit',
        ('#159947', '#00a878', '#00a6b5', '#087cc5', '#2443b3'))
    context = f'Run {row.run_number}, LS {row.ls_number}\u2013{row.ls_end}, {row.era}'
    examples = (
        ('Muons__diMuonHistograms__GlbGlbMuon_LM', 'DiMuon LM', 'prefit_histogram'),
        ('Muons__MuonRecoAnalyzer__GlbMuon_Glb_eta', r'Global $\eta$', 'prefit_histogram_eta'),
        ('Muons__MuonRecoAnalyzer__GlbMuon_Glb_pt', r'Global $p_T$', 'prefit_histogram_pt'),
        ('Muons__diMuonHistograms__GlbGlbMuon_HM', 'DiMuon HM', 'prefit_histogram_hm'),
        ('Muons__globalMuons__GeneralProperties__NumberOfMeanRecHitsPerTrack_glb',
         'Global hits', 'prefit_histogram_global_hits'),
    )
    for stem, label, name in examples:
        me = saved['me_names'].index(stem)
        reference, axis = saved['basis'][me], saved['axes'][me]
        fitted = observation_basis(reference, parameters[me], 0)
        weights = parameters[me]['weights'][0]
        k = len(weights)
        colors = palette(np.linspace(0, 1, k))
        edges = np.asarray(axis['edges'])
        counts = dataset['histograms'][me][0]
        fraction = counts / counts.sum()
        components = fitted['probabilities'] * weights[None, :]
        np.testing.assert_allclose(components.sum(1), decoded[me][0], rtol=2e-5, atol=2e-7)
        x, curves = smooth_gaussians(axis, fitted)
        curves = curves * weights[None, :]
        fig, ax = plt.subplots(figsize=(13, 7), layout='constrained')
        for gaussian in range(k):
            ax.plot(x, curves[:, gaussian], color=colors[gaussian], linestyle='--', linewidth=1.6,
                    label='Gaussian prefit' if gaussian == 0 else None)
        # Bin-integrated sums match the fitted likelihood; pT is displayed to 80 GeV.
        ax.stairs(components.sum(1), edges, color='#1874c6', linewidth=2.5,
                  label='Gaussian prefit sum', zorder=3)
        ax.stairs(fraction, edges, color='black', linewidth=1.4, label='ME input', zorder=4)
        ax.set(xlabel=axis_label(stem), ylabel='Bin fraction',
               xlim=(edges[0], min(80, edges[-1]) if stem.endswith('_pt') else edges[-1]),
               ylim=(0, max(curves.max(), fraction.max(), components.sum(1).max())*1.55))
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[i] for i in (2, 0, 1)], [labels[i] for i in (2, 0, 1)], loc='upper right')
        ax.text(.025, .96, f'{label}\n{k} Gaussians; N = {counts.sum():,}',
                transform=ax.transAxes, va='top')
        hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None, rlabel=context)
        save(fig, name)

    me = saved['me_names'].index(examples[0][0])
    k = len(saved['basis'][me]['weights'])
    colors = palette(np.linspace(0, 1, k))
    features = cache['features'][0, parameter_slices(saved['basis'])[me]].reshape(3, k)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout='constrained')
    index = np.arange(1, k+1)
    for ax, values, label in zip(axes, features, (r'Weight $w$', r'Mean $\mu$', r'Log-width $\log\sigma$')):
        ax.bar(index, values, color=colors, width=.65)
        ax.set_ylabel(label)
        ax.axhline(0, color='black', linewidth=.7)
    axes[0].set_ylim(0, max(features[0].max()*1.25, .1))
    axes[1].set_ylim(0, 1.05)
    axes[2].set(xlabel='Gaussian index', xticks=index, xlim=(.4, k+.6))
    hep.cms.label(ax=axes[0], text='Work in Progress', data=True, com=None, rlabel='DiMuon LM')
    save(fig, 'prefit_parameters')
    print(f'Prefit example: {context}; K={k}; {3*k} raw features; means/widths on the 0\u20131 ME axis')


def model_architecture():
    """Show feature compression and one masked-ME prediction; omit mask flags."""
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon
    import torch

    from scripts.models.core import load_checkpoint, restore_model

    source = OUT / 'model' / '02_json_dcs_rr_muon' / 'ls_group_1pb' / '03_ae_gmm_deviance'
    spec, saved, _ = load_checkpoint(source)
    model = restore_model(spec, saved)
    layers = [layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)]
    widths = [layers[0].in_features] + [layer.out_features for layer in layers]
    assert len(widths) == 5
    assert widths[0] == saved['input_dim'] + len(saved['me_names'])
    assert widths[-1] == saved['input_dim']

    fig, ax = plt.subplots(figsize=(14, 7), layout='constrained')
    ax.set(xlim=(0, 19), ylim=(-4.6, 4.9), aspect='equal')
    ax.axis('off')
    centers = np.linspace(1.7, 17.3, 5)
    names = ('Input features', 'Encoder', 'Latent', 'Decoder', 'Predicted features')
    colors = ('#5268cc', '#884bc8', '#884bc8', '#009d8d', '#009d8d')
    orange = '#dc7627'
    block_width, block_height = 2.4, .60
    rows = np.linspace(3., -3., len(saved['me_names']))
    masked = 3  # One illustrated pass; inference repeats this for every ME.
    hidden = np.linspace(-2.05, 2.05, 10)
    latent = np.linspace(-.9, .9, widths[2])
    ax.add_patch(Polygon([(2.95, 3.3), (9.5, 1.15), (9.5, -1.15), (2.95, -3.3)],
                         facecolor='#f3ecfc', edgecolor='none', zorder=0))
    ax.add_patch(Polygon([(9.5, 1.15), (16.05, 3.3), (16.05, -3.3), (9.5, -1.15)],
                         facecolor='#e3f6f0', edgecolor='none', zorder=0))

    # Only the seven visible ME blocks connect to the encoder.
    for me, y in enumerate(rows):
        if me != masked:
            for other in hidden:
                ax.plot([centers[0]+block_width/2, centers[1]], [y, other],
                        color=colors[0], alpha=.15, linewidth=.65, zorder=1)
    for left, right, first, last, color in (
            (centers[1], centers[2], hidden, latent, colors[1]),
            (centers[2], centers[3], latent, hidden, colors[3])):
        for y in first:
            for other in last:
                ax.plot([left, right], [y, other], color=color, alpha=.17, linewidth=.7, zorder=1)
    for me, y in enumerate(rows):
        for other in hidden:
            ax.plot([centers[3], centers[4]-block_width/2], [other, y], color=colors[3],
                    alpha=.55 if me == masked else .10,
                    linewidth=1.1 if me == masked else .6, zorder=1)

    for me, y in enumerate(rows):
        target = me == masked
        for x, output in ((centers[0], False), (centers[4], True)):
            edge = orange if target else colors[4] if output else colors[0]
            fill = '#009d8d' if target and output else '#fff4e9' if target else '#edf0ff' if not output else '#eef8f5'
            ax.add_patch(FancyBboxPatch((x-block_width/2, y-block_height/2), block_width, block_height,
                boxstyle='round,pad=0.03,rounding_size=0.10', facecolor=fill,
                edgecolor=edge, linewidth=2 if target else 1.1,
                linestyle='--' if target and not output else '-', zorder=3))
            label = ('Predicted' if output else 'Hidden') if target else f'ME {me+1}'
            ax.text(x, y, label, ha='center', va='center',
                    color='white' if target and output else orange if target else '#172640', zorder=4)

    # The dots summarize dense layers; their true sizes are labeled above.
    for x, values, color, radius in ((centers[1], hidden, colors[1], .14),
                                    (centers[2], latent, colors[2], .105),
                                    (centers[3], hidden, colors[3], .14)):
        for y in values:
            ax.add_patch(Circle((x, y), radius, facecolor='white', edgecolor=color,
                               linewidth=1.7, zorder=3))
    feature_widths = [saved['input_dim'], *widths[1:]]
    for x, name, count, color in zip(centers, names, feature_widths, colors):
        ax.text(x, 4.4, name, ha='center', va='center', weight='bold', color='#172640')
        ax.text(x, 3.72, str(count), ha='center', va='center', weight='bold', color=color)
    for first, last, color, label in ((2.95, centers[2]-.05, colors[1], 'ENCODER'),
                                     (centers[2]+.05, 16.05, colors[3], 'DECODER')):
        ax.plot([first, first, last, last], [-3.65, -3.83, -3.83, -3.65], color=color, linewidth=1.5)
        ax.text((first+last)/2, -4.22, label, ha='center', va='center', color=color)
    folder = OUT / 'plots' / 'slides'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / 'model_architecture.svg', bbox_inches='tight')
    save(fig, 'model_architecture')
    print('Saved feature-flow diagram:', ' -> '.join(map(str, feature_widths)))
    print('Auxiliary mask flags omitted from the illustration; actual first-layer input:', widths[0])


def model_objective():
    """Show the original-bin target and decoded prediction entering the loss."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from scripts.models.core import load_checkpoint

    source = OUT / 'model' / '02_json_dcs_rr_muon' / 'ls_group_1pb' / '03_ae_gmm_deviance'
    _, saved, _ = load_checkpoint(source)
    assert saved['settings']['loss'] == 'input_histogram_deviance'
    assert saved['settings'].get('loss_normalization') is None

    fig, ax = plt.subplots(figsize=(15, 6), layout='constrained')
    ax.set(xlim=(0, 22), ylim=(0, 7.2))
    ax.axis('off')
    boxes = (
        (.4, 4.7, 6.7, 1.9, '#5268cc', '#edf0ff', 'Original hidden ME', r'$n_b$'),
        (.4, 1.1, 6.7, 1.9, '#009d8d', '#e3f6f0', 'Decoded prediction',
         r'$\hat n_b=N\hat q_b$'),
        (9.3, 4.4, 12.1, 2.2, '#dc7627', '#fff4e9', 'Masked-ME deviance',
         r'$D=2\sum_b[n_b\ln(n_b/\hat n_b)-n_b+\hat n_b]$'),
        (9.3, .7, 12.1, 2.4, '#884bc8', '#f3ecfc', 'Training objective',
         r'$\mathcal{L}_B=\frac{1}{|B|}\sum_{i\in B}D_{i,m_i}$'),
    )
    for x, y, width, height, color, fill, label, formula in boxes:
        ax.add_patch(FancyBboxPatch((x, y), width, height,
            boxstyle='round,pad=0.04,rounding_size=0.20', facecolor=fill,
            edgecolor=color, linewidth=1.6))
        ax.text(x+width/2, y+height*.74, label, color=color, weight='bold',
                ha='center', va='center')
        ax.text(x+width/2, y+height*.32, formula, color='#172640', ha='center', va='center')
    for first, last, color in (((7.2, 5.65), (9.18, 5.65), '#5268cc'),
                                ((7.2, 2.05), (9.18, 4.85), '#009d8d'),
                                ((3.0, 4.6), (3.0, 3.12), '#8091aa'),
                                ((15.35, 4.28), (15.35, 3.22), '#884bc8')):
        ax.add_patch(FancyArrowPatch(first, last, arrowstyle='-|>', mutation_scale=20,
                                     linewidth=1.5, color=color))
    ax.text(3.4, 3.88, r'$N=\sum_b n_b$', ha='left', va='center', color='#5268cc')
    folder = OUT / 'plots' / 'slides'
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / 'model_objective.svg', bbox_inches='tight')
    save(fig, 'model_objective')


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
    gaussian_count_selection()
    prefit_features()
    model_architecture()
    model_objective()


if __name__ == '__main__':
    main()
