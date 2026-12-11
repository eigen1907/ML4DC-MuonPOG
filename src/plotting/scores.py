"""Plot saved LS scores and optional training losses; no model fitting."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import mplhep as hep
import numpy as np
import pandas as pd
from PIL import Image

from src.config import (CAMPAIGNS, DEFAULT_CAMPAIGN, FLOW_MATCHING, IDS, MAIN_PREDICTIONS,
                        MODEL_MES, PLOTS_MODEL_OUT, PREDICT_OUT, REFERENCE_SCORE, SUMMARY_OUT,
                        TRAIN_OUT)


LS_COLORS = {"Good": "#27834b", "DCS-only Bad": "#8056b3", "RR-muon Unknown": "#e69f00",
             "RR-muon Bad": "#c43c3c"}
LINEAR_SCORE_QUANTILE = .999
SCORE_MIN = .2
SCORE_FIGSIZE = (17, 7.5)
SCORE_POINT_SIZE = 15
ME_LABELS = {'relPFIso_R03': 'Isolation', 'GlbMuon_Glb_eta': r'Global $\eta$',
             'GlbMuon_Glb_phi': r'Global $\phi$', 'GlbMuon_Glb_pt': r'Global $p_T$',
             'GlbGlbMuon_HM': 'DiMuon HM', 'GlbGlbMuon_LM': 'DiMuon LM',
             'NumberOfMeanRecHitsPerTrack_glb': 'Global hits',
             'NumberOfValidRecHitsPerTrack_sta': 'Standalone hits'}
ME_COLORS = {'relPFIso_R03': '#1f77b4', 'GlbMuon_Glb_eta': '#ff7f0e',
             'GlbMuon_Glb_phi': '#17becf', 'GlbMuon_Glb_pt': '#228833',
             'GlbGlbMuon_HM': '#9467bd', 'GlbGlbMuon_LM': '#8c564b',
             'NumberOfMeanRecHitsPerTrack_glb': '#e377c2',
             'NumberOfValidRecHitsPerTrack_sta': '#7f7f7f'}


def independent_test(frame):
    """Retain strictly held-out Test runs, excluding same-run development fragments."""
    mask = frame.split.eq('test')
    if 'test_group' in frame:
        mask &= frame.test_group.ne('same_run_test')
    return frame.loc[mask]


def entries_plot_mask(frame):
    """Hide the isolated 398647/36–38 observation on Entries axes only."""
    last = frame['ls_end'] if 'ls_end' in frame else frame.ls_number
    isolated = frame.run_number.eq(398647) & frame.ls_number.ge(36) & last.le(38)
    return ~isolated


def quality_labels(frame):
    """Exclusive reasons for the operational Good/Bad quality labels.

    Test uses RR-muon Bad, DCS-only Bad, then RR status. Reserved fitting
    cohorts display their saved campaign qualification, whose RR/JSON conditions
    differ. Raw metadata stay unchanged.
    """
    rr = frame['rr_label'] if 'rr_label' in frame else frame['label']
    dcs = frame.dcs_pass.fillna(False).to_numpy(dtype=bool)
    labels = np.select([rr.eq('bad'), ~dcs, rr.eq('good')],
                       ['RR-muon Bad', 'DCS-only Bad', 'Good'],
                       default='RR-muon Unknown')
    if {'split', 'quality_pass'}.issubset(frame):
        reserved = frame.split.isin(('train', 'validation', 'complexity_fit', 'complexity_evaluate'))
        labels[(reserved & frame.quality_pass.fillna(False)).to_numpy(bool)] = 'Good'
    return pd.Series(labels, index=frame.index, name='quality_label')


def campaign_categories(campaign, frame=None):
    """Ordered display categories for the campaign's actual Good conditions."""
    if campaign not in CAMPAIGNS:
        raise ValueError('Expected a supported quality campaign for display labels')
    categories = {'good': ('Good', '#27834b')}
    if frame is not None and (~frame.dcs_pass.fillna(False).astype(bool)).any():
        categories['json_bad'] = ('DCS JSON Bad', '#8056b3')
    categories['rr_notset'] = ('Muon NOTSET', '#e69f00')
    if frame is not None and (~frame.rr_muon_status.fillna('MISSING').isin(('GOOD', 'BAD', 'NOTSET'))).any():
        categories['rr_missing'] = ('Muon MISSING', '#00a6a6')
    categories['rr_bad'] = ('Muon Bad', '#c43c3c')
    return categories


def campaign_labels(frame, campaign):
    """Display failed campaign criteria, with RR failure taking priority.

    Bad means the required criterion did not pass, including non-GOOD RR states.
    These labels do not replace the operational labels used by saved evaluations.
    """
    categories = campaign_categories(campaign, frame)
    status = frame.rr_muon_status.fillna('MISSING')
    dcs_pass = frame.dcs_pass.fillna(False).astype(bool)
    labels = pd.Series('Good', index=frame.index, name='campaign_quality_label')
    if 'json_bad' in categories:
        labels.loc[~dcs_pass] = categories['json_bad'][0]
    if 'rr_missing' in categories:
        labels.loc[~status.isin(('GOOD', 'BAD', 'NOTSET'))] = categories['rr_missing'][0]
    labels.loc[status.eq('NOTSET')] = categories['rr_notset'][0]
    labels.loc[status.eq('BAD')] = categories['rr_bad'][0]
    if 'campaign_pass' in frame:
        np.testing.assert_array_equal(labels.eq('Good'), frame.campaign_pass.fillna(False).astype(bool))
    return labels


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    score_plot = any(part.startswith('score_') for part in path.parts)
    metadata = {}
    if any(part.startswith('score_vs_') for part in path.parts):
        ax = fig.axes[0]
        if 'ls_no_group' in path.parts:
            reference = Path(*(part if part != 'ls_no_group' else 'ls_group_1pb' for part in path.parts))
            if reference.is_file():
                with Image.open(reference) as image:
                    limits = json.loads(image.info.get('ScoreAxes', 'null'))
                if limits is not None:
                    ax.set_ylim(limits['ylim'])
            if ax.get_xlabel() == 'Entries':
                if ax.get_xscale() != 'log':
                    ax.set_xscale('log')
                ax.set_xlim(.1, 1e5)
        # Keep the exact displayed limits in the PNG, without a sidecar file.
        metadata['ScoreAxes'] = json.dumps(dict(xscale=ax.get_xscale(),
            xlim=ax.get_xlim(), ylim=ax.get_ylim()))
    fig.savefig(path, dpi=160, bbox_inches=None if score_plot else "tight", metadata=metadata)
    plt.close(fig)


def scatter_legend(ax, **kwargs):
    """Show full-color, readable legend dots without changing plotted points."""
    legend = ax.legend(scatterpoints=1, **kwargs)
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([144])
            handle.set_alpha(1)
    return legend


def inside_legend(ax, *, scatter=True, ncol=1, loc='upper right', resize=True, **kwargs):
    """Keep a default-font legend inside the axes, with space above the data."""
    kwargs.pop('bbox_to_anchor', None)
    legend = (scatter_legend(ax, ncol=ncol, loc=loc, **kwargs) if scatter
              else ax.legend(ncol=ncol, loc=loc, **kwargs))
    # An inside legend must not make constrained_layout shrink the axes around it.
    legend.set_in_layout(False)
    fig = ax.figure
    fig.canvas.draw()
    bounds = legend.get_window_extent(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    horizontal = max(1., bounds.width/(.94*ax.bbox.width))
    vertical = max(1., bounds.height/(.5*ax.bbox.height))
    if resize and (horizontal > 1 or vertical > 1):
        fig.set_size_inches(width*horizontal, height*vertical)
        fig.canvas.draw()
        bounds = legend.get_window_extent(fig.canvas.get_renderer())
    headroom = min(.55, bounds.height/ax.bbox.height+.05)
    transform = ax.yaxis.get_transform()
    low, high = transform.transform(np.asarray(ax.get_ylim()))
    ax.set_ylim(top=float(transform.inverted().transform(low+(high-low)/(1-headroom))))
    return legend


def ls_coordinates(frame):
    """Centers in consecutive original-LS order, aligned to the input index."""
    if not frame.index.is_unique:
        raise ValueError('LS coordinates need unique observation indices')
    ordered = frame.sort_values(['run_number', 'ls_number', 'dataset'])
    sizes = (ordered.n_ls.to_numpy(float) if 'n_ls' in ordered
             else np.ones(len(ordered), dtype=float))
    if not np.isfinite(sizes).all() or (sizes < 1).any() or (sizes != np.floor(sizes)).any():
        raise ValueError('Expected positive integer LS group sizes')
    centers = np.cumsum(sizes)-sizes/2-.5
    return pd.Series(centers, index=ordered.index).reindex(frame.index)


def ls_axis(ax, frame, *, separators=True):
    """Show sparse Run ticks over concatenated LS; groups occupy their LS span."""
    ordered = frame.sort_values(['run_number', 'ls_number', 'dataset'])
    positions = ls_coordinates(ordered)
    sizes = ordered.n_ls.to_numpy(float) if 'n_ls' in ordered else np.ones(len(ordered))
    if separators and len(ordered):
        datasets = ordered.dataset.to_numpy()
        years = ordered.dataset.str.extract(r'/Run(20\d\d)', expand=False).fillna('').to_numpy()
        for first in np.flatnonzero(datasets[1:] != datasets[:-1])+1:
            year_change = years[first] != years[first-1]
            ax.axvline(float(positions.iloc[first]-sizes[first]/2),
                color='0.5' if year_change else '0.75',
                linewidth=1.4 if year_change else .6, alpha=.8, zorder=0)
    runs, centers = [], []
    for run, rows in ordered.groupby('run_number', sort=False):
        run_positions = positions.loc[rows.index]
        run_sizes = rows.n_ls if 'n_ls' in rows else pd.Series(1., index=rows.index)
        runs.append(run)
        centers.append(((run_positions-run_sizes/2).min()+(run_positions+run_sizes/2).max())/2)
    total = float(sizes.sum())
    if runs:
        gap, ticks = total/8, [0]
        for index in range(1, len(runs)-1):
            if centers[index]-centers[ticks[-1]] >= gap and centers[-1]-centers[index] >= gap:
                ticks.append(index)
        if len(runs) > 1:
            ticks.append(len(runs)-1)
        ax.set_xticks([centers[i] for i in ticks], [str(runs[i]) for i in ticks])
    ax.tick_params(axis='x', which='both', top=False)
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set(xlim=(-.5, max(.5, total-.5)), xlabel='Run')



def _ordered(scores):
    if scores.duplicated(IDS).any():
        raise ValueError("Duplicate dataset/run/LS rows")
    return scores.sort_values(
        ["run_number", "ls_number", "dataset"]).reset_index(drop=True)


def _values(frame, threshold):
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("A positive finite threshold is required")
    values = frame.anomaly_score.to_numpy(dtype=float, na_value=np.nan) / threshold
    if (values[np.isfinite(values)] < 0).any():
        raise ValueError("Anomaly scores must be nonnegative")
    return values


def _limits(values, *, log=False):
    finite = values[np.isfinite(values)]
    if log:
        positive = np.r_[1., finite[finite > 0]]
        return positive.min() * .8, positive.max() * 1.25
    upper = np.quantile(finite, LINEAR_SCORE_QUANTILE) if len(finite) else 1
    return 0, max(1.1, upper)


def _years(frame):
    return sorted(frame.dataset.str.extract(r"/Run(20\d\d)", expand=False).dropna().unique())


def _period(years):
    years = sorted({str(year) for year in years})
    if len(years) > 1 and int(years[-1]) - int(years[0]) + 1 == len(years):
        return f"{years[0]}–{years[-1]}"
    return ", ".join(years)


def _distribution(frame, threshold, path, log=True, *, campaign, label="Test"):
    hep.style.use("CMS")
    values = _values(frame, threshold)
    limits = _limits(values, log=log)
    bins = np.geomspace(*limits, 61) if log else np.linspace(*limits, 61)
    fig, ax = plt.subplots(figsize=SCORE_FIGSIZE, layout="constrained")
    labels = campaign_labels(frame, campaign)
    for status, color in campaign_categories(campaign, frame).values():
        selected = values[labels.eq(status)]
        scored = np.isfinite(selected)
        visible = scored & ((selected > 0) if log else True)
        if scored.any():
            legend_label = f"{status} ({scored.sum():,})"
            ax.hist(selected[visible], bins=bins, weights=np.full(visible.sum(), 1 / scored.sum()),
                    histtype="step", linewidth=2, color=color, label=legend_label)
    ax.axvline(1, color="black", linestyle="--")
    ax.set(xlabel="Score", ylabel="Fraction", xlim=limits)
    if log:
        ax.set_xscale("log")
    inside_legend(ax, scatter=False, resize=False, frameon=True, facecolor='white', framealpha=1.)
    hep.cms.label(ax=ax, text="Work in Progress", data=True, com=None, rlabel=label)
    save(fig, path)


def label_score_views(frame, threshold, folder, *, campaign, label="Test", timeline=False):
    """Draw all independent Test labels together, Good only, and non-Good only."""
    hep.style.use("CMS")
    frame = _ordered(frame)
    folder = Path(folder)
    values = _values(frame, threshold)
    categories = campaign_categories(campaign, frame)
    labels = campaign_labels(frame, campaign)
    entries = frame.eta_entries.to_numpy(dtype=float, na_value=np.nan)
    if (entries[np.isfinite(entries)] < 0).any():
        raise ValueError("Global muon eta entries must be nonnegative")
    finite = np.isfinite(values) & np.isfinite(entries)
    if not timeline:
        finite &= entries_plot_mask(frame).to_numpy()
    grouped = 'n_ls' in frame
    x = ls_coordinates(frame).to_numpy() if timeline else entries
    x_high = max(1., float(entries[finite].max()) if finite.any() else 0.)
    x_low = .9*float(entries[finite].min()) if grouped and finite.any() else 0.
    y_high = max(1.1, float(values[finite].max()) if finite.any() else 0.)
    visible = finite & ((values > 0) if timeline else True)
    bad_categories = {key: value for key, value in categories.items() if key != 'good'}
    views = [
        ('by_label.png', categories),
        ('by_label_good_only.png', {'good': categories['good']}),
        ('by_label_bad_only.png', bad_categories),
    ]
    for filename, shown in views:
        has_points = any((finite & labels.eq(status).to_numpy()).any() for status, _ in shown.values())
        if not has_points:
            (folder/filename).unlink(missing_ok=True)
            continue
        fig, ax = plt.subplots(figsize=SCORE_FIGSIZE, layout="constrained")
        for status, color in shown.values():
            selected = visible & labels.eq(status).to_numpy()
            if not (finite & labels.eq(status).to_numpy()).any():
                continue
            ax.scatter(x[selected], values[selected], s=SCORE_POINT_SIZE, color=color, alpha=.9,
                       linewidths=0, rasterized=True, label=status)
        if timeline:
            ls_axis(ax, frame)
            ax.set_ylim(SCORE_MIN, _limits(values, log=True)[1])
            ax.set_yscale('log')
        else:
            ax.set_xscale('log' if grouped else 'symlog', **({} if grouped else {'linthresh': 1}))
            ax.set_yscale('symlog', linthresh=.01)
            ax.set(xlabel='Entries', xlim=(x_low, x_high), ylim=(SCORE_MIN, y_high))
        ax.set_ylabel('Score')
        ax.axhline(1, color="black", linestyle="--")
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            inside_legend(ax, ncol=min(len(handles), 4), resize=False)
        hep.cms.label(ax=ax, text="Work in Progress", data=True, com=None, rlabel=label)
        save(fig, folder/filename)


def dominant_me(frame, me_names=None, me_scales=None):
    """Largest ME score in the saved aggregation's units; missing rows get -1."""
    names = MODEL_MES if me_names is None else me_names
    terms = frame[[f'term_{me}' for me in range(len(names))]].to_numpy(float)
    scales = np.ones(len(names)) if me_scales is None else np.asarray(me_scales, dtype=float)
    if (not len(names) or scales.shape != (len(names),) or not np.isfinite(scales).all()
            or (scales <= 0).any() or np.isinf(terms).any()
            or (terms[np.isfinite(terms)] < 0).any()):
        raise ValueError('Expected nonnegative ME terms and positive fixed ME scales')
    observed = np.isfinite(terms)
    driver = np.argmax(np.where(observed, terms/scales, -np.inf), axis=1)
    driver[~observed.any(1)] = -1
    return driver


def driver_score_views(frame, threshold, folder, *, label="Test", me_names=None, me_scales=None):
    """Color the same scored Test observations by their dominant ME on both axes."""
    hep.style.use("CMS")
    folder = Path(folder)
    names = MODEL_MES if me_names is None else me_names
    driver = dominant_me(frame, names, me_scales)
    values = _values(frame, threshold)
    entries = frame.eta_entries.to_numpy(dtype=float, na_value=np.nan)
    if (entries[np.isfinite(entries)] < 0).any():
        raise ValueError('Global muon eta entries must be nonnegative')
    grouped = 'n_ls' in frame
    finite = np.isfinite(entries) & np.isfinite(values) & (driver >= 0)
    if grouped:
        finite &= entries > 0
    for timeline in (False, True):
        selected = finite if timeline else finite & entries_plot_mask(frame).to_numpy()
        x_high = max(1, float(entries[selected].max())) if selected.any() else 1
        x_low = .9*float(entries[selected].min()) if grouped and selected.any() else 0
        y_high = max(1.1, float(values[selected].max())) if selected.any() else 1.1
        fig, ax = plt.subplots(figsize=SCORE_FIGSIZE, layout='constrained')
        x = ls_coordinates(frame).to_numpy() if timeline else entries
        for me, name in enumerate(names):
            visible = selected & (driver == me)
            if not visible.any():
                continue
            short = name.rsplit('__', 1)[-1]
            ax.scatter(x[visible], values[visible], s=SCORE_POINT_SIZE, alpha=.85, linewidths=0,
                       color=ME_COLORS.get(short, plt.get_cmap('tab10')(me)), rasterized=True,
                       label=ME_LABELS.get(short, short))
        if timeline:
            ls_axis(ax, frame)
        else:
            if grouped:
                ax.set_xscale('log')
            else:
                ax.set_xscale('symlog', linthresh=1)
            ax.set(xlabel='Entries', xlim=(x_low, x_high))
        ax.set_yscale('symlog', linthresh=.01)
        ax.axhline(1, color='black', linestyle='--')
        ax.set(ylabel='Score', ylim=(SCORE_MIN, y_high))
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            inside_legend(ax, ncol=max(3, (len(handles)+1)//2), resize=False)
        hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None, rlabel=label)
        axis_folder = folder/('score_vs_ls' if timeline else 'score_vs_entries')
        save(fig, axis_folder/'by_driver_me.png')


def confusion_view(frame, threshold, path, *, campaign, label="Test"):
    """Flag fractions under the campaign's required JSON/RR display conditions."""
    hep.style.use("CMS")
    values = frame.anomaly_score.to_numpy(dtype=float, na_value=np.nan)
    labels = campaign_labels(frame, campaign)
    categories = campaign_categories(campaign, frame)
    statuses = [status for status, _ in categories.values()]
    counts = np.array([[int((labels.eq(status) & np.isfinite(values) & (values <= threshold)).sum()),
                        int((labels.eq(status) & np.isfinite(values) & (values > threshold)).sum())]
                       for status in statuses], dtype=int).reshape(-1, 2).T
    totals = counts.sum(axis=0, keepdims=True)
    fractions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
    fig, ax = plt.subplots(figsize=(14, 7.5), layout="constrained")
    artist = ax.imshow(fractions if statuses else np.zeros((2, 1)),
                       cmap="Blues", vmin=0, vmax=1, aspect='auto')
    fig.colorbar(artist, ax=ax)
    for row in range(2):
        for column in range(len(statuses)):
            percent = f"{fractions[row, column]:.1%}" if totals[0, column] else "n/a"
            ax.text(column, row, f"{counts[row, column]:,}\n{percent}", ha="center", va="center",
                    color="white" if fractions[row, column] > .6 else "black")
    ax.set(xticks=np.arange(len(statuses)), xticklabels=statuses,
           yticks=[0, 1], yticklabels=["Not flagged", "Flagged"])
    for tick, (_, color) in zip(ax.get_xticklabels(), categories.values()):
        tick.set_color(color)
    ax.tick_params(which="both", length=0)
    hep.cms.label(ax=ax, text="Work in Progress", data=True, com=None, rlabel=label)
    save(fig, path)


def cleanup_legacy_plots(folder):
    """Remove obsolete pre-reorganization score_over_* plot files and folders."""
    folder = Path(folder)
    if not folder.is_dir():
        return
    for old in folder.glob('score_over_*'):
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()


def plot_stage(scores, history, threshold, folder, *, me_names=None, me_scales=None, campaign=None):
    """Write independent Test score views and an optional training loss curve."""
    hep.style.use("CMS")
    scores = scores.assign(quality_label=quality_labels(scores))
    folder = Path(folder)
    cleanup_legacy_plots(folder)
    campaign = campaign or next((name for name in CAMPAIGNS if name in folder.parts), DEFAULT_CAMPAIGN)
    test = _ordered(independent_test(scores))
    period = _period(_years(test))
    label = f"{period} Test" if period and period != "2025" else "Test"
    cohort = (history or {}).get('cohort_label') or ('Grouped LS' if 'n_ls' in scores else None)
    if cohort:
        label = label.replace('Test', f'Test ({cohort})', 1)
    _distribution(test, threshold, folder/'score_distribution.png', campaign=campaign, label=label)
    confusion_view(test, threshold, folder / "confusion_matrix.png",
                   campaign=campaign, label=label)
    label_score_views(test, threshold, folder/'score_vs_entries', campaign=campaign, label=label)
    label_score_views(test, threshold, folder/'score_vs_ls', campaign=campaign, label=label, timeline=True)
    if any(name.startswith('term_') for name in test):
        driver_score_views(test, threshold, folder,
                           label=label, me_names=me_names, me_scales=me_scales)
    if history is not None:
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        for key, label in (("train", "Train"), ("validation", "Validation")):
            values = history[key]
            ax.plot(np.arange(1, len(values) + 1), values, label=label)
        if history.get("best_epoch"):
            ax.axvline(history["best_epoch"], color="black", linestyle="--", label="Best epoch")
        ax.set(xlabel="Epoch", ylabel="Loss")
        inside_legend(ax, scatter=False)
        years = history.get("training_years")
        if years is None:
            years = _years(scores.loc[scores.split.isin(("train", "validation"))])
        period = _period(years)
        label = period or "Training"
        hep.cms.label(ax=ax, text="Work in Progress", data=True, com=None, rlabel=label)
        save(fig, folder / "loss.png")



def read_scores(folder):
    """Use the RR/DCS snapshot frozen with the predictions."""
    scores = pd.read_parquet(folder / "scores.parquet")
    if not {'rr_label', 'dcs_pass', 'quality_pass', 'common_test'}.issubset(scores):
        raise ValueError('Expected frozen quality metadata and a common-Test flag')
    return scores


def history_for(checkpoint):
    import torch

    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint/'model.pt' if checkpoint.is_dir() else checkpoint,
                       map_location='cpu', weights_only=False)
    history = dict(saved["history"])
    history['training_years'] = (history.get('training_years') or saved.get('training_years')
                                or (saved.get('signature') or {}).get('training_years'))
    if saved.get('ls_grouping') or saved.get('ls_mode') == 'ls_group_1pb':
        history['cohort_label'] = 'Grouped LS'
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[MAIN_PREDICTIONS], help="One or more prediction directories from the same checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file or directory for the loss curve")
    parser.add_argument("--output", type=Path, help="Plot directory; default: mirror the input path under output/plots/models")
    args = parser.parse_args()
    if len(args.input) > 1 and args.output is None:
        parser.error("Use --output when combining prediction directories")
    records = [json.loads((folder / "metrics.json").read_text()) for folder in args.input]
    metrics = records[0]
    candidates = [(folder / record["checkpoint"] if record.get("checkpoint")
                   else TRAIN_OUT / (record.get("experiment") or folder.name))
                  for folder, record in zip(args.input, records)]
    if any(record.get(key) != metrics.get(key) for record in records[1:]
           for key in ("experiment", "threshold", "quantile", "signature", "split_policy")):
        raise ValueError("Combined predictions must share the experiment, calibration and training signature")
    if any(candidate.resolve() != candidates[0].resolve() for candidate in candidates[1:]):
        raise ValueError("Combined predictions must use the same checkpoint")
    scores = pd.concat([read_scores(folder) for folder in args.input], ignore_index=True)
    if scores.duplicated(IDS).any():
        raise ValueError("Duplicate dataset/run/LS rows across prediction directories")
    checkpoint = args.checkpoint
    if checkpoint is None and candidates[0].exists():
        checkpoint = candidates[0]
    history = (history_for(checkpoint) if checkpoint is not None
               and metrics.get('experiment') != REFERENCE_SCORE else None)
    try:
        relative = args.input[0].resolve().relative_to(PREDICT_OUT.resolve())
    except ValueError:
        relative = Path(args.input[0].name)
    output = args.output if args.output is not None else PLOTS_MODEL_OUT / relative
    if metrics.get('score_mode') == 'norm_max':
        scales_path = SUMMARY_OUT / relative / 'scales.csv'
        if not scales_path.is_file():
            scales_path = args.input[0] / 'scales.csv'
        reference = pd.read_csv(scales_path)
        me_names, me_scales = reference.ME.tolist(), reference.normal_MSE_q975.to_numpy(float)
    elif checkpoint is not None and metrics.get('experiment') != FLOW_MATCHING:
        from src.models.core import load_checkpoint

        _, saved, _ = load_checkpoint(checkpoint)
        me_names, me_scales = saved['me_names'], saved.get('me_scales')
    else:
        me_names, me_scales = None, None
    plot_stage(scores, history, metrics["threshold"], output, me_names=me_names, me_scales=me_scales,
               campaign=metrics.get('campaign') or (metrics.get('signature') or {}).get('campaign'))
    print("Saved plots to", output)


if __name__ == "__main__":
    main()
