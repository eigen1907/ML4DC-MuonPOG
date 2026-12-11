"""Generate Muon-6 Fail and All-Good Golden-JSON run tables and 1-slide-per-run Muon plots."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import mplhep as hep
import numpy as np
import pandas as pd
import torch

from src.config import MAIN_PREDICTIONS, PREDICT_OUT, SLIDES_OUT, SUMMARY_OUT
from src.dataset.metadata_io import load_oms_ls, load_rr_registry
from src.models.core import load_checkpoint
from src.plotting.models.study_cases import axis_label, cached_prefit_rows, inference, load_histograms
from src.plotting.models.good_runs import RR_SUMMARY_DETAILS
from src.plotting.models.scores import ME_LABELS, campaign_labels, independent_test


MUON6_SPECS = (
    ('l1t', 'l1t-l1t', 'rr_l1t_status', 'L1T Fail', '#332288'),
    ('l1t_muon', 'l1t-l1tmu', 'rr_l1mu_status', 'L1T Muon Fail', '#56b4e9'),
    ('dt', 'dt-dt', 'rr_dt_status', 'DT Fail', '#009e73'),
    ('gem', 'gem-gem', 'rr_gem_status', 'GEM Fail', '#cc79a7'),
    ('rpc', 'rpc-rpc', 'rr_rpc_status', 'RPC Fail', '#d62728'),
    ('csc', 'csc-csc', 'rr_csc_status', 'CSC Fail', '#e69f00'),
)
ME_GRID_ORDER = (
    'Muons__MuonRecoAnalyzer__GlbMuon_Glb_pt',
    'Muons__MuonRecoAnalyzer__GlbMuon_Glb_eta',
    'Muons__MuonRecoAnalyzer__GlbMuon_Glb_phi',
    'Muons__Isolation__global__relPFIso_R03',
    'Muons__diMuonHistograms__GlbGlbMuon_HM',
    'Muons__diMuonHistograms__GlbGlbMuon_LM',
    'Muons__globalMuons__GeneralProperties__NumberOfMeanRecHitsPerTrack_glb',
    'Muons__standAloneMuonsUpdatedAtVtx__HitProperties__NumberOfValidRecHitsPerTrack_sta',
)


def _load_rr_registry(years):
    return load_rr_registry([int(y) for y in years])


def _load_oms_pileup(frame):
    """Return recorded-lumi-weighted pileup per observation for timeline context."""
    from src.dataset.grouping import recorded_pileup

    if 'n_ls' in frame and 'ls_end' in frame and 'recorded_lumi_pb' in frame:
        return recorded_pileup(frame)
    oms = load_oms_ls(sorted(int(y) for y in frame.era.str[:4].unique()))[
        ['run_number', 'ls_number', 'pileup']]
    matched = frame[['run_number', 'ls_number']].merge(oms, on=['run_number', 'ls_number'], how='left')
    return pd.Series(matched['pileup'].to_numpy(dtype=float), index=frame.index)


def _rr_fail_notes(registry, run_number, ls_first, ls_last, active_keys):
    """Collect deduplicated Run Registry cause/comment snippets overlapping [ls_first, ls_last]."""
    rec = registry.get(int(run_number), {})
    if rec.get('deleted') or rec.get('rr_dataset') == 'online':
        return ''
    notes = []
    for key in active_keys:
        for iv in rec.get('components', {}).get(key, []):
            if iv['status'] == 'GOOD':
                continue
            if max(int(ls_first), iv['start']) <= min(int(ls_last), iv['end']):
                parts = [p.strip() for p in (iv.get('cause') or '', iv.get('comment') or '') if p and p.strip()]
                text = f"{key.split('-')[0].upper()} {iv['status']}"
                if parts:
                    text += f": {' / '.join(parts)}"
                if text not in notes:
                    notes.append(text)
    return '; '.join(notes)


def _ensure_muon6_columns(frame, registry):
    """Ensure all 6 Muon-6 status columns exist (fallback to RR lookup for older snapshots)."""
    frame = frame.copy()
    is_grouped = 'ls_end' in frame.columns
    for _, key, col, _, _ in MUON6_SPECS:
        if col in frame.columns:
            continue
        vals = np.full(len(frame), 'MISSING', dtype=object)
        for run, idx in frame.groupby('run_number', sort=False).indices.items():
            rec = registry.get(int(run), {})
            if rec.get('deleted') or rec.get('rr_dataset') == 'online':
                continue
            ranges = rec.get('components', {}).get(key, [])
            starts = frame['ls_number'].iloc[idx].to_numpy(int)
            ends = frame['ls_end'].iloc[idx].to_numpy(int) if is_grouped else starts
            n_ls = frame['n_ls'].iloc[idx].to_numpy(int) if is_grouped else np.ones(len(idx), dtype=int)
            for pos_i, (s, e, nl) in enumerate(zip(starts, ends, n_ls)):
                counts = {}
                for iv in ranges:
                    a, b = max(int(s), iv['start']), min(int(e), iv['end'])
                    if a <= b:
                        counts[iv['status']] = counts.get(iv['status'], 0) + (b - a + 1)
                if sum(counts.values()) < nl:
                    counts['MISSING'] = nl - sum(counts.values())
                vals[idx[pos_i]] = next(iter(counts)) if len(counts) == 1 else '+'.join(sorted(counts))
        frame[col] = vals
    if 'rr_muon6_pass' not in frame.columns:
        cols = [col for _, _, col, _, _ in MUON6_SPECS]
        frame['rr_muon6_pass'] = frame[cols].eq('GOOD').all(axis=1)
    return frame


def _format_ls(row):
    first = int(row['ls_number'])
    last = int(row.get('ls_end', first))
    return str(first) if last == first else f'{first}–{last}'


def _short_me(stem):
    suffix = stem.rsplit('__', 1)[-1]
    return ME_LABELS.get(suffix, suffix).replace('$', '')


def _golden_status(series):
    if series.all():
        return 'All'
    if series.any():
        return 'Partial'
    return 'None'


def _markdown_table(df, columns):
    if df.empty:
        return '_No matching runs._\n'
    view = df[columns].copy()
    header = '| ' + ' | '.join(columns) + ' |'
    sep = '| ' + ' | '.join('---' for _ in columns) + ' |'
    lines = [header, sep]
    for _, row in view.iterrows():
        cells = []
        for col in columns:
            val = row[col]
            if isinstance(val, float):
                cell = f'{val:.2f}' if np.isfinite(val) else ''
            else:
                cell = str(val).replace('|', '/').replace('\n', ' ').strip()
            cells.append(cell)
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def build_tables(good, registry):
    """Build aggregate detector summary, Muon-6 Fail run table, and All-Good Golden peak table."""
    # 1. Detector summary (clean All Good + each Muon-6 component & substatus)
    det_rows = []
    clean = good.loc[good['rr_muon6_pass']]
    det_rows.append(dict(
        category='All Good (Muon-6 GOOD)',
        status='GOOD',
        runs=int(clean['run_number'].nunique()),
        flagged_runs=int(clean.loc[clean['flagged'], 'run_number'].nunique()),
        groups=len(clean),
        flagged_groups=int(clean['flagged'].sum()),
        flag_pct=100.0 * float(clean['flagged'].mean()) if len(clean) else np.nan,
        median_score=float(clean['score'].median()) if len(clean) else np.nan,
        max_score=float(clean['score'].max()) if len(clean) else np.nan,
    ))
    for _, _, col, label, _ in MUON6_SPECS:
        sub = good.loc[good[col].ne('GOOD')]
        det_rows.append(dict(
            category=label,
            status='ALL_NON_GOOD',
            runs=int(sub['run_number'].nunique()),
            flagged_runs=int(sub.loc[sub['flagged'], 'run_number'].nunique()),
            groups=len(sub),
            flagged_groups=int(sub['flagged'].sum()),
            flag_pct=100.0 * float(sub['flagged'].mean()) if len(sub) else np.nan,
            median_score=float(sub['score'].median()) if len(sub) else np.nan,
            max_score=float(sub['score'].max()) if len(sub) else np.nan,
        ))
        for st, grp in sub.groupby(col):
            det_rows.append(dict(
                category=label,
                status=str(st),
                runs=int(grp['run_number'].nunique()),
                flagged_runs=int(grp.loc[grp['flagged'], 'run_number'].nunique()),
                groups=len(grp),
                flagged_groups=int(grp['flagged'].sum()),
                flag_pct=100.0 * float(grp['flagged'].mean()) if len(grp) else np.nan,
                median_score=float(grp['score'].median()) if len(grp) else np.nan,
                max_score=float(grp['score'].max()) if len(grp) else np.nan,
            ))
    detector_summary = pd.DataFrame(det_rows)

    # 2. Muon-6 Fail runs table (every Test Good run containing any Muon-6 Fail group)
    fail_run_ids = sorted(good.loc[~good['rr_muon6_pass'], 'run_number'].unique())
    fail_rows = []
    # Priority order for primary category display (most specific muon detector first)
    priority = ('rpc', 'dt', 'gem', 'csc', 'l1t_muon', 'l1t')
    spec_by_name = {name: (key, col, label) for name, key, col, label, _ in MUON6_SPECS}
    for run in fail_run_ids:
        rgrp = good.loc[good['run_number'].eq(run)]
        fgrp = rgrp.loc[~rgrp['rr_muon6_pass']]
        active_desc, active_keys, active_names = [], [], []
        for name, key, col, label, _ in MUON6_SPECS:
            bad_states = sorted(s for s in rgrp[col].unique() if s != 'GOOD')
            if bad_states:
                active_desc.append(f"{label.replace(' Fail', '')} ({'/'.join(bad_states)})")
                active_keys.append(key)
                active_names.append(name)
        primary = next((spec_by_name[n][2] for n in priority if n in active_names), 'Muon-6 Fail')
        # Peak row inside the failing portion (so the slide shows the detector failure itself)
        peak_idx = int(fgrp['score'].idxmax())
        peak = fgrp.loc[peak_idx]
        run_peak_score = float(rgrp['score'].max())
        notes = _rr_fail_notes(registry, run, int(fgrp['ls_number'].min()),
                               int(fgrp['ls_end'].max()), active_keys)
        fail_rows.append(dict(
            run_number=int(run),
            era=str(rgrp['era'].iloc[0]),
            primary_category=primary,
            fail_flags='; '.join(active_desc),
            golden_json=_golden_status(rgrp['golden_json_pass']) if 'golden_json_pass' in rgrp else '',
            total_groups=len(rgrp),
            fail_groups=len(fgrp),
            fail_flagged_groups=int(fgrp['flagged'].sum()),
            fail_flag_pct=100.0 * float(fgrp['flagged'].mean()),
            run_flagged_groups=int(rgrp['flagged'].sum()),
            fail_median_score=float(fgrp['score'].median()),
            fail_max_score=float(peak['score']),
            run_max_score=run_peak_score,
            peak_row_index=peak_idx,
            peak_ls=_format_ls(peak),
            peak_n_entries=int(peak['eta_entries']),
            peak_driver_ME=_short_me(str(peak['driver_ME'])),
            peak_pu=float(peak['pileup']) if np.isfinite(peak['pileup']) else np.nan,
            median_pu=float(rgrp['pileup'].median()) if rgrp['pileup'].notna().any() else np.nan,
            rr_notes=notes[:240],
        ))
    fail_table = pd.DataFrame(fail_rows)
    if not fail_table.empty:
        fail_table = fail_table.sort_values(
            ['fail_flagged_groups', 'fail_max_score', 'run_number'],
            ascending=[False, False, True],
        ).reset_index(drop=True)

    # 3. All-Good Golden-JSON peaks table (Slide 19 "green peaks")
    all_good_mask = good['rr_muon6_pass']
    if 'rr_all_pass' in good.columns:
        all_good_mask = all_good_mask & good['rr_all_pass']
    if 'golden_json_pass' in good.columns:
        all_good_mask = all_good_mask & good['golden_json_pass']
    ag = good.loc[all_good_mask]
    ag_rows = []
    for run, rgrp in ag.groupby('run_number', sort=True):
        flagged_n = int(rgrp['flagged'].sum())
        if flagged_n == 0:
            continue
        peak_idx = int(rgrp['score'].idxmax())
        peak = rgrp.loc[peak_idx]
        full_run = good.loc[good['run_number'].eq(run)]
        has_other_fail = bool((~full_run['rr_muon6_pass']).any())
        other_note = ''
        if has_other_fail:
            other_flags = []
            for _, _, col, label, _ in MUON6_SPECS:
                bad_states = sorted(s for s in full_run[col].unique() if s != 'GOOD')
                if bad_states:
                    other_flags.append(f"{label.replace(' Fail', '')} ({'/'.join(bad_states)})")
            other_note = 'Same run also has: ' + '; '.join(other_flags)
        ag_rows.append(dict(
            run_number=int(run),
            era=str(rgrp['era'].iloc[0]),
            golden_json='All',
            total_groups=len(rgrp),
            flagged_groups=flagged_n,
            flag_pct=100.0 * flagged_n / len(rgrp),
            median_score=float(rgrp['score'].median()),
            max_score=float(peak['score']),
            peak_row_index=peak_idx,
            peak_ls=_format_ls(peak),
            peak_n_entries=int(peak['eta_entries']),
            peak_driver_ME=_short_me(str(peak['driver_ME'])),
            peak_pu=float(peak['pileup']) if np.isfinite(peak['pileup']) else np.nan,
            median_pu=float(rgrp['pileup'].median()) if rgrp['pileup'].notna().any() else np.nan,
            run_context=other_note,
        ))
    all_good_table = pd.DataFrame(ag_rows)
    if not all_good_table.empty:
        all_good_table['multi_group'] = all_good_table['flagged_groups'] >= 2
        all_good_table = all_good_table.sort_values(
            ['max_score', 'flagged_groups', 'run_number'],
            ascending=[False, False, True],
        ).drop(columns='multi_group').reset_index(drop=True)
    return detector_summary, fail_table, all_good_table


def _render_run_slide(run_frame, peak_row, saved, counts_per_me, predictions_per_me,
                      title_category, subtitle_note, output_path, pdf=None):
    """Render one 16:9 presentation-ready slide: score+PU timeline on top, 8 MEs below."""
    fig = plt.figure(figsize=(16, 9), constrained_layout=False)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.25, 1.0, 1.0],
                  left=0.055, right=0.955, top=0.86, bottom=0.065, hspace=0.40, wspace=0.26)

    run_num = int(peak_row['run_number'])
    era = str(peak_row['era'])
    peak_ls = _format_ls(peak_row)
    peak_score = float(peak_row['score'])
    driver_label = _short_me(str(peak_row['driver_ME']))
    n_flagged = int(run_frame['flagged'].sum())
    n_total = len(run_frame)
    golden_str = _golden_status(run_frame['golden_json_pass']) if 'golden_json_pass' in run_frame else 'N/A'
    med_pu = float(run_frame['pileup'].median()) if run_frame['pileup'].notna().any() else np.nan
    pu_txt = f'{med_pu:.1f}' if np.isfinite(med_pu) else 'N/A'

    fig.text(0.055, 0.955, f'CMS Work in Progress  |  Run {run_num} ({era})  —  {title_category}',
             fontsize=14, fontweight='bold', va='top')
    fig.text(0.055, 0.922,
             f'Peak LS {peak_ls} (Score = {peak_score:.2f}, Driver: {driver_label})  |  '
             f'Flagged: {n_flagged}/{n_total} groups  |  Golden JSON: {golden_str}  |  Median PU: {pu_txt}',
             fontsize=10.5, color='#222222', va='top')
    if subtitle_note:
        fig.text(0.055, 0.892, subtitle_note[:165], fontsize=9, color='#555555', va='top')

    # Top panel: Score vs LS + Pileup twin axis
    ax_top = fig.add_subplot(gs[0, :])
    ls_mid = 0.5 * (run_frame['ls_number'].to_numpy(float) + run_frame['ls_end'].to_numpy(float))
    scores = run_frame['score'].to_numpy(float)

    clean_mask = run_frame['rr_muon6_pass'].to_numpy(bool)
    if clean_mask.any():
        ax_top.scatter(ls_mid[clean_mask], scores[clean_mask], s=22, color='#999999',
                       alpha=0.85, linewidths=0, label='All Good (Muon-6)', zorder=2)
    for _, _, col, label, color in MUON6_SPECS:
        m = run_frame[col].ne('GOOD').to_numpy(bool)
        if m.any():
            ax_top.scatter(ls_mid[m], scores[m], s=28, color=color,
                           alpha=0.92, linewidths=0, label=label, zorder=3)

    peak_mid = 0.5 * (float(peak_row['ls_number']) + float(peak_row['ls_end']))
    ax_top.axvspan(float(peak_row['ls_number']) - 0.5, float(peak_row['ls_end']) + 0.5,
                   color='#ffd700', alpha=0.25, zorder=1)
    ax_top.scatter([peak_mid], [peak_score], s=140, marker='*', color='#ffd700',
                   edgecolors='black', linewidths=0.9, label=f'Plotted peak (LS {peak_ls})', zorder=5)
    ax_top.axhline(1.0, color='black', linestyle='--', linewidth=1.0, zorder=2)

    y_hi = max(1.8, float(np.nanmax(scores)) * 1.45)
    ax_top.set_yscale('log')
    ax_top.set_ylim(0.25, y_hi)
    ax_top.set_xlabel('Lumisection', fontsize=10)
    ax_top.set_ylabel('Score / thr', fontsize=10)
    ax_top.tick_params(labelsize=9)
    ax_top.grid(True, axis='y', alpha=0.22)

    if run_frame['pileup'].notna().any():
        ax_pu = ax_top.twinx()
        pu_vals = run_frame['pileup'].to_numpy(float)
        ax_pu.plot(ls_mid, pu_vals, color='#3a6ea5', alpha=0.35, linewidth=1.2, linestyle='-', label='Pileup')
        ax_pu.set_ylabel('Pileup', fontsize=9.5, color='#3a6ea5')
        ax_pu.tick_params(axis='y', labelsize=8.5, colors='#3a6ea5')
        pu_max = max(70.0, float(np.nanmax(pu_vals)) * 1.15)
        ax_pu.set_ylim(0, pu_max)

    ax_top.legend(loc='upper right', fontsize=8.5, ncol=4, framealpha=0.88, markerscale=1.1)

    # Bottom 2x4 grid: 8 Muon Reconstruction MEs for peak LS group
    me_index = {stem: i for i, stem in enumerate(saved['me_names'])}
    thr = float(saved['threshold'])
    driver_stem = str(peak_row['driver_ME'])
    ordered_mes = [m for m in ME_GRID_ORDER if m in me_index]
    for m in saved['me_names']:
        if m not in ordered_mes:
            ordered_mes.append(m)

    for grid_pos, stem in enumerate(ordered_mes[:8]):
        m = me_index[stem]
        r_idx, c_idx = divmod(grid_pos, 4)
        ax = fig.add_subplot(gs[1 + r_idx, c_idx])
        edges = np.asarray(saved['axes'][m]['edges'], dtype=float)
        counts = np.asarray(counts_per_me[m], dtype=float)
        pred = np.asarray(predictions_per_me[m], dtype=float)
        n = int(counts.sum())
        obs = counts / n if n > 0 else np.full_like(counts, np.nan)
        me_ratio = float(peak_row[f'term_{m}']) / thr if np.isfinite(peak_row[f'term_{m}']) else np.nan
        is_driver = (stem == driver_stem)
        is_flagged_me = np.isfinite(me_ratio) and me_ratio > 1.0

        ax.stairs(obs, edges, color='black', linewidth=1.2, label='Observed', zorder=4)
        ax.stairs(pred, edges, color='#c43c3c', linewidth=1.35, label='Predicted', zorder=3)
        if n > 0:
            x_step = np.repeat(edges, 2)[1:-1]
            o_step = np.repeat(obs, 2)
            p_step = np.repeat(pred, 2)
            ax.fill_between(x_step, o_step, p_step, color='#e07a5f', alpha=0.22, zorder=2)

        peak_y = max(float(np.nanmax(obs)) if n > 0 else 0.0, float(np.nanmax(pred)), 1e-6)
        ax.set_ylim(0, peak_y * 1.38)
        if stem.endswith('_pt'):
            ax.set_xlim(0, 80)
        elif stem.endswith('_sta'):
            ax.set_xlim(0, 65)

        suffix = stem.rsplit('__', 1)[-1]
        me_title = ME_LABELS.get(suffix, suffix)
        ratio_txt = f'{me_ratio:.2f}' if np.isfinite(me_ratio) else 'N/A'
        tag = ' [DRIVER]' if is_driver else (' [>1]' if is_flagged_me else '')
        title_color = '#b2182b' if is_flagged_me else '#111111'
        ax.set_title(f'{me_title}{tag}  (S={ratio_txt}, N={n:,})',
                     fontsize=9.2, fontweight='bold' if is_flagged_me else 'normal',
                     color=title_color, pad=3)
        ax.set_xlabel(axis_label(stem), fontsize=8.5)
        if c_idx == 0:
            ax.set_ylabel('Bin fraction', fontsize=8.5)
        ax.tick_params(labelsize=8)
        if is_flagged_me:
            for spine in ax.spines.values():
                spine.set_edgecolor('#b2182b')
                spine.set_linewidth(1.8 if is_driver else 1.2)
        if grid_pos == 0:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.85)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    if pdf is not None:
        pdf.savefig(fig, dpi=150)
    plt.close(fig)


def render_deck(canonical, good, table, saved, spec, metadata, out_dir, pdf_path, *,
                category_col, note_col, label_fn):
    """Run exact frozen inference on selected peak rows and render 1 slide per run."""
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    if table.empty:
        if pdf_path.exists():
            pdf_path.unlink()
        return 0
    peak_indices = table['peak_row_index'].to_numpy(dtype=int)
    selected = canonical.loc[peak_indices].copy()
    dataset = load_histograms(saved, selected)
    dataset['_prefit_override'] = cached_prefit_rows(saved, metadata, canonical, selected)
    _, _, predictions = inference(spec, saved, dataset)

    out_dir.mkdir(parents=True, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for i, (_, trow) in enumerate(table.iterrows()):
            run = int(trow['run_number'])
            rframe = good.loc[good['run_number'].eq(run)].sort_values('ls_number')
            prow = good.loc[int(trow['peak_row_index'])]
            counts_i = [dataset['histograms'][m][i] for m in range(len(saved['me_names']))]
            preds_i = [predictions[m][i] for m in range(len(saved['me_names']))]
            title_cat = label_fn(trow)
            note = str(trow[note_col]) if note_col and pd.notna(trow[note_col]) else ''
            slug = str(trow[category_col]).lower().replace(' ', '_').replace('/', '_') if category_col else 'all_good'
            png = out_dir / f'run_{run}_{trow["era"]}_{slug}.png'
            _render_run_slide(rframe, prow, saved, counts_i, preds_i, title_cat, note, png, pdf=pdf)
    return len(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=MAIN_PREDICTIONS,
                        help='GMM prediction directory (default: ls_group_1pb/02_ae_gmm)')
    parser.add_argument('--output', type=Path, default=SLIDES_OUT / 'run_reports',
                        help='Output directory for 1-slide-per-run PNGs, PDFs, and Markdown tables')
    parser.add_argument('--all-fail-slides', action='store_true',
                        help='Render slides for ALL Muon-6 Fail runs (default: flagged Muon-6 Fail runs)')
    parser.add_argument('--all-good-top', type=int, default=20,
                        help='Max number of flagged All-Good Golden-JSON runs to render as slides')
    parser.add_argument('--runs', type=int, nargs='+',
                        help='Optional explicit list of run numbers to render in addition to defaults')
    args = parser.parse_args()

    torch.set_num_threads(4)
    hep.style.use('CMS')
    source = args.input
    metadata = json.loads((source / 'metrics.json').read_text())
    spec, saved, _ = load_checkpoint(source / metadata['checkpoint'])
    if spec.KIND != 'gmm':
        raise ValueError('run_reports requires a GMM model prediction directory (02_ae_gmm)')

    canonical = pd.read_parquet(source / 'scores.parquet')
    if 'ls_end' not in canonical.columns:
        canonical = canonical.assign(ls_end=canonical['ls_number'], n_ls=1)
    years = sorted(canonical['era'].str[:4].unique())
    registry = _load_rr_registry(years)
    canonical = _ensure_muon6_columns(canonical, registry)

    test = independent_test(canonical)
    good = test.loc[campaign_labels(test, metadata['campaign']).eq('Good')
                    & np.isfinite(test['anomaly_score'])].copy()
    thr = float(saved['threshold'])
    good['score'] = good['anomaly_score'] / thr
    terms = good[[f'term_{m}' for m in range(len(saved['me_names']))]].to_numpy(float)
    good['driver_ME'] = [saved['me_names'][int(idx)] for idx in np.nanargmax(terms, axis=1)]
    good['pileup'] = _load_oms_pileup(good)

    detector_summary, fail_table, all_good_table = build_tables(good, registry)

    relative = source.resolve().relative_to(PREDICT_OUT.resolve())
    summary_dir = SUMMARY_OUT / relative / 'run_reports'
    summary_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    detector_summary.to_csv(summary_dir / 'detector_summary.csv', index=False)
    fail_table.drop(columns=['peak_row_index'], errors='ignore').to_csv(
        summary_dir / 'muon6_fail_runs.csv', index=False)
    all_good_table.drop(columns=['peak_row_index'], errors='ignore').to_csv(
        summary_dir / 'all_good_golden_peaks.csv', index=False)

    # Write clean Markdown report combining all tables
    md_parts = [
        f'# Run Report — `{relative}` (threshold = `{thr:.2f}`)\n',
        '## 1. Independent Test Good Breakdown (Muon-6 Clean vs Subdetector/L1T Fail)\n',
        _markdown_table(detector_summary, [
            'category', 'status', 'runs', 'flagged_runs', 'groups',
            'flagged_groups', 'flag_pct', 'median_score', 'max_score',
        ]),
        '## 2. Muon-6 Fail Runs in Independent Test Good\n',
        _markdown_table(fail_table, [
            'run_number', 'era', 'fail_flags', 'golden_json', 'fail_groups',
            'fail_flagged_groups', 'fail_flag_pct', 'fail_max_score',
            'peak_ls', 'peak_driver_ME', 'median_pu', 'rr_notes',
        ]),
        '## 3. All-Good Golden-JSON Flagged Peak Runs (Slide 19 Candidates)\n',
        _markdown_table(all_good_table, [
            'run_number', 'era', 'total_groups', 'flagged_groups', 'flag_pct',
            'median_score', 'max_score', 'peak_ls', 'peak_driver_ME', 'peak_pu', 'run_context',
        ]),
    ]
    report_md = '\n'.join(md_parts)
    (summary_dir / 'run_report.md').write_text(report_md)
    (args.output / 'run_report.md').write_text(report_md)

    # Select runs for 1-slide-per-run decks
    fail_slides = fail_table if args.all_fail_slides else fail_table.loc[fail_table['fail_flagged_groups'] > 0]
    if args.runs:
        extra = fail_table.loc[fail_table['run_number'].isin(args.runs)]
        fail_slides = pd.concat([fail_slides, extra]).drop_duplicates('run_number').reset_index(drop=True)
    ag_slides = all_good_table.head(args.all_good_top)
    if args.runs:
        extra_ag = all_good_table.loc[all_good_table['run_number'].isin(args.runs)]
        ag_slides = pd.concat([ag_slides, extra_ag]).drop_duplicates('run_number').reset_index(drop=True)

    n_fail = render_deck(
        canonical, good, fail_slides, saved, spec, metadata,
        args.output / 'muon6_fail', args.output / 'muon6_fail_runs_slides.pdf',
        category_col='primary_category', note_col='rr_notes',
        label_fn=lambda r: f"{r['fail_flags']}",
    )
    n_ag = render_deck(
        canonical, good, ag_slides, saved, spec, metadata,
        args.output / 'all_good_golden', args.output / 'all_good_golden_peaks_slides.pdf',
        category_col=None, note_col='run_context',
        label_fn=lambda r: 'All Good (Golden JSON)',
    )
    print(f'Saved run tables to {summary_dir} and {args.output / "run_report.md"}', flush=True)
    print(f'Rendered {n_fail} Muon-6 Fail slides ({args.output / "muon6_fail_runs_slides.pdf"}) '
          f'and {n_ag} All-Good Golden peak slides ({args.output / "all_good_golden_peaks_slides.pdf"})', flush=True)


if __name__ == '__main__':
    main()
