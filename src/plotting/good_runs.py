"""Plot campaign-Good Test scores with metadata and representative intervals.

Point selection is exploratory: it does not fit models or tune thresholds.
RR context is matched to each plotted LS interval, rather than its whole run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import mplhep as hep
import numpy as np
import pandas as pd
import torch

from src.config import (FLOW_MATCHING, MAIN_PREDICTIONS, OMS_DATA, PLOTS_MODEL_OUT, PREDICT_OUT,
                        PU_COVERAGE_SPLIT_POLICY, REFERENCE_SCORE, RR_DATA, SUMMARY_OUT)
from src.models.core import load_checkpoint, normalized_max, score_terms
from src.plotting.scores import (quality_labels, campaign_labels, cleanup_legacy_plots,
                                 independent_test, save, inside_legend,
                                 ls_axis, ls_coordinates, entries_plot_mask, SCORE_MIN,
                                 SCORE_FIGSIZE, SCORE_POINT_SIZE)


COMPONENTS = {
    'muon': 'muon-muon', 'rpc': 'rpc-rpc', 'gem': 'gem-gem', 'dt': 'dt-dt', 'csc': 'csc-csc',
    'tracking': 'tracker-track', 'pixel': 'tracker-pixel', 'strip': 'tracker-strip',
    'l1t': 'l1t-l1t', 'l1t_muon': 'l1t-l1tmu',
    'ecal': 'ecal-ecal', 'hcal': 'hcal-hcal',
    'egamma': 'egamma-egamma', 'jetmet': 'jetmet-jetmet', 'lumi': 'lumi-lumi',
}
STATE_ORDER = ('GOOD', 'BAD', 'STANDBY', 'EXCLUDED', 'NOTSET', 'NO VALUE FOUND', 'EMPTY')


def select_points(good, statuses=None, *, ls_quality=False):
    """Keep RR-associated examples and a control alongside high-score cases."""
    stats = good.groupby('run_number').agg(groups=('score', 'size'), median=('score', 'median'),
                                         maximum=('score', 'max'), flagged=('flagged', 'sum'))
    isolated = stats.loc[(stats.maximum > 3) & ((stats['median'] < 2)
                         | (stats.maximum > 5*stats['median']) | (stats.groups < 3))]
    selections = {}
    for run in isolated.sort_values('maximum', ascending=False).head(8).index:
        selections[int(good.loc[good.run_number.eq(run), 'score'].idxmax())] = 'Isolated maximum'
    persistent = stats.loc[(stats.groups >= 10) & (stats['median'] > 2)]
    for run, row in persistent.sort_values('median', ascending=False).iterrows():
        selected = good.loc[good.run_number.eq(run)]
        index = int((selected.score-row['median']).abs().idxmin())
        selections.setdefault(index, 'Persistent band')
    selected_runs = set(good.loc[list(selections), 'run_number'])
    frequent = stats.loc[(stats.flagged > 0) & ~stats.index.isin(selected_runs)]
    for run in frequent.sort_values('flagged', ascending=False).head(3).index:
        selections[int(good.loc[good.run_number.eq(run), 'score'].idxmax())] = 'Frequent flags'
    required = {}
    if statuses is not None:
        for component, status, limit in (('rpc', 'Bad', 1), ('rpc', 'Excluded', 1), ('rpc', 'Standby', 1),
                                         ('gem', 'Excluded', 2), ('dt', 'Bad', 1)):
            candidates = good.loc[good.flagged.fillna(False)
                                  & statuses[component+'_status'].eq(status)]
            runs = candidates.groupby('run_number').size().sort_values(ascending=False, kind='stable')
            for run in runs.head(limit).index:
                rows = candidates.loc[candidates.run_number.eq(run)]
                index = int((rows.score-rows.score.median()).abs().idxmin())
                reason = f'{component.upper()} {status} representative'
                required[index] = required[index]+'; '+reason if index in required else reason
    represented_runs = set(good.loc[list(required), 'run_number'])
    frequent_indices = [index for index, reason in selections.items()
                        if reason == 'Frequent flags' and good.loc[index, 'run_number'] not in represented_runs]
    if frequent_indices:
        index = max(frequent_indices, key=lambda index: stats.loc[good.loc[index, 'run_number'], 'flagged'])
        required[index] = 'Frequent flags'
    driver_names = good.driver_ME if 'driver_ME' in good else pd.Series('', index=good.index)
    isolation = good.loc[good.flagged.fillna(False) & driver_names.str.endswith('relPFIso_R03')]
    if len(isolation):
        required[int(isolation.score.idxmax())] = 'Isolation representative'
    if 'driver_contribution_percent' in good:
        band = good.loc[good.flagged.fillna(False) & good.era.eq('2026C')]
        if len(band):
            band = band.loc[band.driver_ME.eq(band.driver_ME.mode().iloc[0])]
            required[int((band.score-band.score.median()).abs().idxmin())] = '2026C representative'
        if statuses is not None:
            candidates = good.loc[good.flagged.fillna(False)
                                  & statuses.hcal_status.str.contains('Bad')
                                  & good.driver_ME.str.endswith('relPFIso_R03')]
            if len(candidates):
                run = candidates.groupby('run_number').size().idxmax()
                rows = candidates.loc[candidates.run_number.eq(run)]
                required[int((rows.score-rows.score.median()).abs().idxmin())] = 'HCAL Bad representative'
    if 'common_test' in good:
        qualified = good.campaign_pass if ls_quality else good.campaign_run_pass
        controls = good.loc[good.common_test & qualified & ~good.flagged.fillna(False)]
        if len(controls):
            controls = controls.loc[controls.score.le(controls.score.median())]
            required[int(controls.eta_entries.idxmax())] = 'Training-quality Good control'
    if 'driver_ME' not in good:
        for name, mask in (('2026C', good.era.eq('2026C')), ('PU < 10', good.pileup.lt(10)),
                           ('High NLL', good.signed_delta_nll.gt(0)),
                           ('Low NLL', good.signed_delta_nll.lt(0))):
            rows = good.loc[mask & good.flagged.fillna(False)]
            if len(rows):
                required[int(rows.score.idxmax())] = f'{name} representative'
    # Cover the common branches as well as threshold exceedances.
    for driver in driver_names.loc[driver_names.ne('')].value_counts().head(3).index:
        rows = good.loc[driver_names.eq(driver)]
        flagged = rows.loc[rows.flagged.fillna(False)]
        if len(flagged):
            run = flagged.groupby('run_number').size().idxmax()
            band = flagged.loc[flagged.run_number.eq(run)]
            required[int((band.score-band.score.median()).abs().idxmin())] = 'Driver-band representative'
        controls = rows.loc[~rows.flagged.fillna(False) & rows.eta_entries.ge(rows.eta_entries.median())]
        if len(controls):
            required[int((controls.score-controls.score.median()).abs().idxmin())] = 'Below-threshold driver band'
    dense = good.loc[good.eta_entries.ge(good.eta_entries.median()) & good.score.gt(0)]
    if len(dense):
        counts, edges = np.histogram(np.log10(dense.score), bins=30)
        peaks = [i for i in range(1, len(counts)-1)
                 if counts[i] >= counts[i-1] and counts[i] > counts[i+1]]
        for i in sorted(peaks, key=lambda i: counts[i], reverse=True)[:3]:
            center = (edges[i]+edges[i+1])/2
            required[int((np.log10(dense.score)-center).abs().idxmin())] = 'Dense Good band'
    if not selections and not required:
        raise ValueError('No high-scoring Test Good cases are available')
    remaining = good.loc[[index for index in selections if index not in required]].sort_values(
        'score', ascending=False).head(max(0, 24-len(required)))
    selections.update(required)
    selected = good.loc[list(required)+remaining.index.tolist()].sort_values('score', ascending=False).copy()
    selected['selection_reason'] = [selections[int(index)] for index in selected.index]
    selected['point_id'] = [f'P{index:02d}' for index in range(1, len(selected)+1)]
    return selected


def rr_context(good, selected, *, components=None, allow_missing=False):
    """Count exact inclusive LS overlaps; preserve text on selected points."""
    registry = {}
    for year in sorted(good.era.str[:4].unique()):
        for row in json.loads((RR_DATA/f'{year}.json').read_text())['runs']:
            run = int(row['run_number'])
            if run in registry:
                raise ValueError('Multiple RR records for one physical run')
            registry[run] = row
    labels = pd.DataFrame(index=good.index)
    counts_table, texts = [], []
    point_ids = selected.point_id.to_dict()
    for name, key in (COMPONENTS if components is None else components).items():
        values = {}
        for run, groups in good.groupby('run_number', sort=False):
            record = registry.get(int(run), {})
            ranges = ([] if record.get('deleted') or record.get('rr_dataset') == 'online' else
                      record.get('components', {}).get(key, []))
            for row in groups[['ls_number', 'ls_end', 'n_ls']].itertuples():
                index = row.Index
                counts = {}
                for interval in ranges:
                    first, last = max(int(row.ls_number), interval['start']), min(int(row.ls_end), interval['end'])
                    if first > last:
                        continue
                    status, number = interval['status'], last-first+1
                    counts[status] = counts.get(status, 0)+number
                    if index in point_ids:
                        texts.append(dict(point_id=point_ids[index], run_number=int(run),
                            ls_number=int(row.ls_number), ls_end=int(row.ls_end), component=key,
                            overlap_start=first, overlap_end=last, overlap_ls=number,
                            status=status, comment=interval['comment'], cause=interval['cause']))
                missing = int(row.n_ls)-sum(counts.values())
                if missing:
                    if not allow_missing or missing < 0:
                        raise ValueError(f'RR LS coverage mismatch for {run}/{row.ls_number}, {key}')
                    counts['MISSING'] = missing
                ordered = sorted(counts, key=lambda state: STATE_ORDER.index(state)
                                 if state in STATE_ORDER else len(STATE_ORDER))
                values[index] = ' + '.join(state.title() for state in ordered)
        labels[name+'_status'] = pd.Series(values)
        for status, indices in labels.groupby(name+'_status').groups.items():
            rows = good.loc[indices]
            flagged = rows.flagged.fillna(False).astype(bool)
            counts_table.append(dict(component=key, status=status, groups=len(rows),
                flagged_groups=int(flagged.sum()), flag_fraction=float(flagged.mean()),
                original_ls=int(rows.n_ls.sum()), flagged_original_ls=int(rows.loc[flagged, 'n_ls'].sum())))
    return labels, pd.DataFrame(counts_table), pd.DataFrame(texts)


def oms_context(selected):
    """Summarize only the physical LS inside each selected observation."""
    tables = {}
    for year in sorted(selected.era.str[:4].unique()):
        raw = json.loads((OMS_DATA/f'{year}.json').read_text())
        table = pd.DataFrame(raw['lumisections'])
        if table.duplicated(['run_number', 'lumisection_number']).any():
            raise ValueError('Duplicate OMS run/LS records')
        tables[year] = table.set_index(['run_number', 'lumisection_number'])
    records = []
    for _, row in selected.iterrows():
        keys = pd.MultiIndex.from_product([[int(row.run_number)], range(int(row.ls_number), int(row.ls_end)+1)])
        rows = tables[row.era[:4]].reindex(keys)
        recorded = rows.recorded_lumi_per_lumisection.to_numpy(float)
        delivered = rows.delivered_lumi_per_lumisection.to_numpy(float)
        pu = rows.pileup.to_numpy(float)
        if len(rows) != int(row.n_ls) or not np.isfinite(recorded).all() or (recorded < 0).any():
            raise ValueError('Missing OMS LS or invalid recorded luminosity in selected group')
        np.testing.assert_allclose(recorded.sum(), row.recorded_lumi_pb, rtol=1e-10, atol=1e-12)
        finite = np.isfinite(pu)
        valid_weight = recorded[finite].sum()
        records.append(dict(point_id=row.point_id,
            pileup_recorded_weighted=float(pu[finite]@recorded[finite]/valid_weight) if valid_weight else np.nan,
            pileup_min=float(pu[finite].min()) if finite.any() else np.nan,
            pileup_median=float(np.median(pu[finite])) if finite.any() else np.nan,
            pileup_max=float(pu[finite].max()) if finite.any() else np.nan,
            delivered_lumi_pb=float(delivered.sum()),
            recorded_fraction=float(recorded.sum()/delivered.sum()) if delivered.sum() > 0 else np.nan,
            beams_stable_all=bool(rows.beams_stable.fillna(False).eq(True).all()),
            cms_active_all=bool(rows.cms_active.fillna(False).eq(True).all()),
            first_time=rows.start_time.iloc[0], last_time=rows.end_time.iloc[-1]))
    return pd.DataFrame(records)



DISPLAY_NAMES = {
    'muon': 'Muon', 'rpc': 'RPC', 'gem': 'GEM', 'dt': 'DT', 'csc': 'CSC',
    'tracking': 'Tracking', 'pixel': 'Pixel', 'strip': 'Strip',
    'l1t': 'L1T', 'l1t_muon': 'L1T Muon',
    'lumi': 'Lumi', 'ecal': 'ECAL', 'hcal': 'HCAL', 'egamma': 'EGamma',
    'jetmet': 'JetMET',
}
RR_SUMMARY_GROUPS = {
    'muon_detectors': ('Muon Detector Fail', ('csc', 'dt', 'gem', 'rpc'), '#d62728'),
    'trigger': ('Trigger Fail', ('l1t', 'l1t_muon'), '#e69f00'),
    'tracker': ('Tracker Fail', ('pixel', 'strip', 'tracking'), '#0072b2'),
    'calorimeter': ('Calorimeter Fail', ('ecal', 'hcal'), '#222222'),
    'egamma': ('EGamma Fail', ('egamma',), '#e7298a'),
    'jetmet': ('JetMET Fail', ('jetmet',), '#00bfc4'),
    'lumi': ('Lumi Fail', ('lumi',), '#8c564b'),
}
RR_SUMMARY_DETAILS = {
    'l1t_and_muon_detectors': (
        ('l1t', 'L1T Fail', '#332288'), ('l1t_muon', 'L1T Muon Fail', '#56b4e9'),
        ('dt', 'DT Fail', '#009e73'), ('gem', 'GEM Fail', '#cc79a7'),
        ('rpc', 'RPC Fail', '#d62728'), ('csc', 'CSC Fail', '#e69f00'),
    ),
    'muon_detectors': (
        ('dt', 'DT Fail', '#0072b2'), ('csc', 'CSC Fail', '#e69f00'),
        ('rpc', 'RPC Fail', '#d62728'), ('gem', 'GEM Fail', '#cc79a7'),
    ),
    'trigger': (('l1t', 'L1T Fail', '#332288'), ('l1t_muon', 'L1T Muon Fail', '#56b4e9')),
    'tracker': (('pixel', 'Pixel Fail', '#0072b2'), ('strip', 'Strip Fail', '#e69f00'),
                ('tracking', 'Tracking Fail', '#7b2cbf')),
    'calorimeter': (('ecal', 'ECAL Fail', '#0072b2'), ('hcal', 'HCAL Fail', '#d55e00')),
}
TOP_LEVEL_GOOD_VIEWS = {
    'all_subsystems': 'good_all_subsystems.png',
    'all_good_only': 'good_all_good_only.png',
    'l1t_and_muon_detectors': 'good_l1t_and_muon_detectors.png',
}


def scatter_axes(scores, *, sample='Test Good', grouped=True, axis_frame=None):
    fig, ax = plt.subplots(figsize=SCORE_FIGSIZE, layout='constrained')
    positive = np.r_[np.asarray(scores)[np.asarray(scores) > 0], 1.]
    ax.set(yscale='log', ylabel='Score', ylim=(SCORE_MIN, max(1.3, positive.max()*1.3)))
    if axis_frame is None:
        ax.set(xscale='log', xlabel='Entries')
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ls_axis(ax, axis_frame)
    ax.axhline(1, color='black', linestyle='--')
    hep.cms.label(ax=ax, text='Work in Progress', data=True, com=None,
                  rlabel=f'2024–2026 {sample}' + (' (Grouped LS)' if grouped else ''))
    return fig, ax


def context_plot(good, masks, folder, relative_path, *, grouped, axis_frame, detailed=False):
    """Draw the same campaign-Good masks on both Entries and the independent Test LS timeline."""
    for timeline in (False, True):
        visible = pd.Series(True, index=good.index) if timeline else entries_plot_mask(good)
        fig, ax = scatter_axes(good.loc[visible, 'score'], grouped=grouped,
                              axis_frame=axis_frame if timeline else None)
        x = ls_coordinates(axis_frame).reindex(good.index) if timeline else good.eta_entries
        for label, mask, color in masks:
            rows = good.loc[mask & visible]
            if rows.empty and not detailed:
                continue
            ax.scatter(x.loc[rows.index], rows.score, s=SCORE_POINT_SIZE, alpha=.85, linewidths=0,
                       color=color, rasterized=True, label=label)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ncol = len(handles) if detailed and len(handles) <= 5 else min(len(handles), 4)
            inside_legend(ax, ncol=ncol, resize=False)
        axis_root = folder/('score_vs_ls' if timeline else 'score_vs_entries')
        save(fig, axis_root/relative_path)


def scatter_rr_state(good, labels, folder, name, *, grouped=True, axis_frame=None):
    """Plot exact RR states for components with non-trivial state breakdowns."""
    colors = {'Good': '#27844c', 'Bad': '#c93232', 'Standby': '#dca526',
              'Good + Standby': '#dca526', 'Good + Bad': '#9a6324',
              'Excluded': '#0072b2', 'Notset': '#7b2cbf', 'No Value Found': '#d336a6',
              'Missing': '#00a6a6', 'Empty': '#e66101'}
    states = sorted(labels.unique(), key=lambda state: (state != 'Good', 'Bad' in state, state))
    masks = [(f'{DISPLAY_NAMES[name]} {state}', labels.eq(state),
              colors.get(state, '#9467bd')) for state in states]
    context_plot(good, masks, folder, Path('good_by_rr_state')/f'{name}.png',
                 grouped=grouped, axis_frame=axis_frame, detailed=True)


def summary_groups(statuses):
    """Group failures of active RR subsystems; exclude JSON and PU criteria."""
    groups = {}
    for key, (label, components, color) in RR_SUMMARY_GROUPS.items():
        failed = statuses[[name+'_status' for name in components]].ne('Good').any(axis=1)
        groups[key] = (label, failed, color)
    return groups


def context_views(good, statuses, pileup, folder, tables, *, grouped, axis_frame):
    """Show subsystem and context failures cleanly without redundant empty views."""
    groups = summary_groups(statuses)
    summaries = {}
    for key, (label, mask, color) in groups.items():
        if key in RR_SUMMARY_DETAILS:
            continue
        # Skip single-component groups that have zero failures in Test Good (e.g. Lumi).
        if not mask.any():
            continue
        summaries[key] = ([('Others', ~mask, '#aaaaaa'), (label, mask, color)], False)
    for category, components in RR_SUMMARY_DETAILS.items():
        masks = [(label, statuses[name+'_status'].ne('Good'), color)
                 for name, label, color in components]
        failed = (groups[category][1] if category in groups
                  else pd.Series(np.logical_or.reduce([mask.to_numpy(bool) for _, mask, _ in masks]),
                                 index=statuses.index))
        summaries[category] = ([('Others', ~failed, '#aaaaaa')]+masks, True)
    # PU is drawn first; detector and trigger failures remain visible on top.
    order = ('calorimeter', 'lumi', 'tracker', 'egamma', 'jetmet', 'trigger', 'muon_detectors')
    highlighted = [('PU < 10 or > 70', pileup.lt(10) | pileup.gt(70), '#7b2cbf')]
    if pileup.isna().any():
        highlighted.append(('PU unavailable', pileup.isna(), '#00a6a6'))
    highlighted.extend(groups[key] for key in order)
    any_failed = np.logical_or.reduce([mask.to_numpy(bool) for _, mask, _ in highlighted])
    summaries['all_subsystems'] = ([('All Good', ~any_failed, '#228833')]+highlighted, False)
    summaries['all_good_only'] = ([('All Good', ~any_failed, '#228833')], False)
    json_masks = [
        ('Others', good.dcs_pass & good.muon_json_pass & good.golden_json_pass, '#aaaaaa'),
        ('Golden JSON Fail', ~good.golden_json_pass, '#0072b2'),
        ('Muon JSON Fail', ~good.muon_json_pass, '#e69f00'),
    ]
    if (~good.dcs_pass).any():
        json_masks.append(('DCS JSON Fail', ~good.dcs_pass, '#8056b3'))
    summaries['json_masks'] = (json_masks, False)
    has_2026c = good.era.eq('2026C').any()
    summaries['pileup'] = ([
        ('10 ≤ PU ≤ 70', pileup.between(10, 70), '#aaaaaa'),
        *(
            [('2026C, PU < 10', good.era.eq('2026C') & pileup.lt(10), '#7b2cbf'),
             ('PU < 10 (other periods)', good.era.ne('2026C') & pileup.lt(10), '#56b4e9')]
            if has_2026c else [('PU < 10', pileup.lt(10), '#56b4e9')]
        ),
        ('PU > 70', pileup.gt(70), '#d89037'),
        ('PU unavailable', pileup.isna(), '#00a6a6')], False)

    expected_subsystem = set()
    records = []
    for category, (masks, detailed) in summaries.items():
        if category in TOP_LEVEL_GOOD_VIEWS:
            relative = Path(TOP_LEVEL_GOOD_VIEWS[category])
        else:
            filename = f'{category}.png'
            expected_subsystem.add(filename)
            relative = Path('good_by_subsystem')/filename
        context_plot(good, masks, folder, relative, grouped=grouped,
                     axis_frame=axis_frame, detailed=detailed)
        for name, mask, _ in masks:
            rows = good.loc[mask]
            records.append(dict(summary=category, category=name, observations=len(rows),
                original_ls=int(rows.n_ls.sum()), flagged=int(rows.flagged.sum())))
    for axis in ('score_vs_ls', 'score_vs_entries'):
        sub = folder/axis/'good_by_subsystem'
        if sub.is_dir():
            for old in sub.glob('*.png'):
                if old.name not in expected_subsystem and old.name != 'nll_direction.png':
                    old.unlink()
    pd.DataFrame(records).to_csv(tables/'summary_counts.csv', index=False)


def contribution_tables(good, saved, tables):
    """For mean scoring the observed-ME terms add exactly to each plotted score."""
    names = saved['me_names']
    terms = good[[f'term_{me}' for me in range(len(names))]].to_numpy(float)
    available = np.isfinite(terms)
    contributions = np.where(available, terms, 0)/available.sum(1)[:, None]/saved['threshold']
    np.testing.assert_allclose(contributions.sum(1), good.score, rtol=1e-12, atol=1e-12)
    fractions = np.divide(contributions, good.score.to_numpy()[:, None],
                          out=np.zeros_like(contributions), where=good.score.to_numpy()[:, None] > 0)
    records = []
    for sample, mask in (('All Test Good', np.ones(len(good), dtype=bool)),
                         ('Flagged Test Good', good.flagged.fillna(False).to_numpy(bool))):
        for me, name in enumerate(names):
            total = contributions[mask].sum()
            records.append(dict(sample=sample, ME=name, groups=int(mask.sum()),
                dominant_groups=int((good.driver_me_index.to_numpy()[mask] == me).sum()),
                score_contribution_percent=float(100*contributions[mask, me].sum()/total) if total else np.nan,
                mean_group_contribution_percent=float(100*fractions[mask, me].mean()) if mask.any() else np.nan))
    pd.DataFrame(records).to_csv(tables/'me_contributions.csv', index=False)
    run_records = []
    for run, indices in good.groupby('run_number').indices.items():
        rows, values = good.iloc[indices], contributions[indices]
        totals = values.sum(0)
        driver = int(totals.argmax())
        run_records.append(dict(run_number=int(run), era=rows.era.iloc[0], groups=len(rows),
            original_ls=int(rows.n_ls.sum()), flagged_groups=int(rows.flagged.fillna(False).sum()),
            flag_fraction=float(rows.flagged.fillna(False).mean()), median_score=float(rows.score.median()),
            maximum_score=float(rows.score.max()), driver_ME=names[driver],
            driver_contribution_percent=float(100*totals[driver]/totals.sum()) if totals.sum() else np.nan))
    pd.DataFrame(run_records).sort_values(['flagged_groups', 'maximum_score'], ascending=False).to_csv(
        tables/'run_summary.csv', index=False)


def max_driver_tables(good, saved, tables):
    """Summarize max-score drivers without treating the terms as additive shares."""
    records = []
    for sample, mask in (('All Test Good', np.ones(len(good), dtype=bool)),
                         ('Flagged Test Good', good.flagged.fillna(False).to_numpy(bool))):
        rows = good.loc[mask]
        for me, name in enumerate(saved['me_names']):
            driver = rows.driver_me_index.eq(me)
            records.append(dict(sample=sample, ME=name, observations=len(rows),
                driver_observations=int(driver.sum()),
                driver_fraction=float(driver.mean()) if len(rows) else np.nan,
                median_ME_score=float(rows[f'term_{me}'].median()/saved['threshold']),
                median_driver_score=float(rows.loc[driver, 'score'].median())))
    pd.DataFrame(records).to_csv(tables/'me_drivers.csv', index=False)
    runs = []
    for run, rows in good.groupby('run_number'):
        driver = rows.driver_ME.value_counts().index[0]
        runs.append(dict(run_number=int(run), era=rows.era.iloc[0], observations=len(rows),
            original_ls=int(rows.n_ls.sum()), flagged_observations=int(rows.flagged.fillna(False).sum()),
            flag_fraction=float(rows.flagged.fillna(False).mean()), median_score=float(rows.score.median()),
            maximum_score=float(rows.score.max()), driver_ME=driver,
            driver_fraction=float(rows.driver_ME.eq(driver).mean()),
            median_runner_up_ratio=float(rows.runner_up_ratio_to_driver.median())))
    pd.DataFrame(runs).sort_values(['flagged_observations', 'maximum_score'], ascending=False).to_csv(
        tables/'run_summary.csv', index=False)


def context_study(source, good, *, grouped, ls_quality, axis_frame, campaign, threshold):
    """Plot only finite Test scores passing this campaign's Good conditions."""
    plotted = axis_frame.loc[campaign_labels(axis_frame, campaign).eq('Good')
                             & np.isfinite(axis_frame.anomaly_score)].copy()
    plotted['score'] = plotted.anomaly_score/threshold
    empty = plotted.iloc[:0].assign(point_id=pd.Series(dtype=str))
    statuses, summary, _ = rr_context(plotted, empty, allow_missing=True)
    selected = select_points(good, statuses.reindex(good.index), ls_quality=ls_quality)
    _, _, context = rr_context(selected, selected, allow_missing=True)
    selected = selected.join(statuses).join(oms_context(selected).set_index('point_id'), on='point_id', rsuffix='_oms')
    selected['campaign_quality_label'] = campaign_labels(selected, campaign)
    hep.style.use('CMS')
    relative = source.resolve().relative_to(PREDICT_OUT.resolve())
    folder, tables = PLOTS_MODEL_OUT/relative, SUMMARY_OUT/relative/'good_run_study'
    cleanup_legacy_plots(folder)
    tables.mkdir(parents=True, exist_ok=True)
    columns = ['dataset', 'point_id', 'selection_reason', 'run_number', 'ls_number', 'ls_end', 'n_ls', 'era',
               'eta_entries', 'score', 'campaign_quality_label']
    columns.extend(name for name in ('driver_ME', 'driver_native_count', 'driver_deviance_per_count',
                   'runner_up_ME', 'runner_up_score', 'runner_up_ratio_to_driver',
                   'driver_contribution_percent', 'raw_nll', 'signed_delta_nll', 'pileup') if name in selected)
    columns.extend(name for name in ('common_test', 'test_group', 'campaign_pass',
                   'campaign_run_pass', 'muon_json_pass', 'rr_muon_status',
                   'rr_rpc_status', 'rr_gem_status') if name in selected)
    selected[columns+list(statuses)+[name for name in selected if name.startswith(('pileup_', 'recorded_', 'delivered_', 'beams_', 'cms_', 'first_', 'last_'))]].to_csv(tables/'points.csv', index=False)
    plotted.loc[plotted.flagged.fillna(False)].assign(
        quality_label=quality_labels(plotted), campaign_quality_label=campaign_labels(plotted, campaign),
        sample='Test Good').join(statuses).to_csv(
            tables/'all_flagged_groups.csv', index=False)
    summary['sample'] = 'Test Good'
    summary.to_csv(tables/'component_summary.csv', index=False)
    context.to_csv(tables/'rr_context.csv', index=False)
    if 'pileup' in plotted:
        pileup = plotted.pileup
    else:
        from src.models.flow_histograms import _pileup

        pileup = pd.Series(_pileup(plotted), index=plotted.index)
    context_views(plotted, statuses, pileup, folder, tables, grouped=grouped, axis_frame=axis_frame)
    single_component_groups = {members[0] for key, (_, members, _) in RR_SUMMARY_GROUPS.items()
                               if len(members) == 1 and key not in RR_SUMMARY_DETAILS}
    expected_states = set()
    for name in DISPLAY_NAMES:
        if name == 'muon':
            continue
        states = set(statuses[name+'_status'].unique())
        # Skip trivial all-Good components and binary duplicates of single-component subsystem summaries.
        if len(states) <= 1 or (name in single_component_groups and states <= {'Good', 'Bad'}):
            continue
        expected_states.add(f'{name}.png')
        scatter_rr_state(plotted, statuses[name+'_status'], folder, name, grouped=grouped, axis_frame=axis_frame)
    for axis in ('score_vs_ls', 'score_vs_entries'):
        sub = folder/axis/'good_by_rr_state'
        if sub.is_dir():
            for old in sub.glob('*.png'):
                if old.name not in expected_states:
                    old.unlink()
    return folder, tables, selected


def flow_direction_view(good, folder, tables, *, grouped, axis_frame):
    """Distinguish the two tails of the saved absolute NLL deviation."""
    records, masks = [], []
    for label, mask, color in (('NLL below Validation mean', good.signed_delta_nll.le(0), '#0072b2'),
                               ('NLL above Validation mean', good.signed_delta_nll.gt(0), '#d55e00')):
        rows = good.loc[mask]
        if rows.empty:
            continue
        masks.append((label, mask, color))
        records.append(dict(direction=label, observations=len(rows),
            flagged=int(rows.flagged.sum()), original_ls=int(rows.n_ls.sum())))
    context_plot(good, masks, folder, Path('good_by_subsystem')/'nll_direction.png',
                 grouped=grouped, axis_frame=axis_frame, detailed=True)
    pd.DataFrame(records).to_csv(tables/'nll_direction.csv', index=False)


def flow_study(source, metadata):
    """Study joint Flow typicality using metadata, without invented ME drivers."""
    checkpoint = (source/metadata['checkpoint']).resolve()
    protected = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (checkpoint, source/'scores.parquet', source/'metrics.json')}
    if protected[checkpoint] != metadata['checkpoint_sha256']:
        raise ValueError('Prediction metadata refers to another checkpoint')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for key in ('experiment', 'campaign', 'ls_mode', 'signature', 'threshold', 'nll_center'):
        if saved[key] != metadata[key]:
            raise ValueError(f'Flow checkpoint and predictions disagree: {key}')
    frame = pd.read_parquet(source/'scores.parquet')
    grouped = saved['ls_mode'] == 'ls_group_1pb'
    if not grouped:
        from src.dataset.grouping import _recorded_luminosity

        frame = frame.assign(ls_end=frame.ls_number, n_ls=1,
                             recorded_lumi_pb=_recorded_luminosity(frame))
    test = independent_test(frame)
    good = test.loc[campaign_labels(test, metadata['campaign']).eq('Good') & np.isfinite(test.anomaly_score)].copy()
    np.testing.assert_allclose(good.raw_nll-saved['nll_center'], good.signed_delta_nll)
    np.testing.assert_allclose(good.signed_delta_nll.abs(), good.anomaly_score)
    np.testing.assert_array_equal(good.flagged.to_numpy(bool), good.anomaly_score.gt(saved['threshold']))
    good['score'] = good.anomaly_score/saved['threshold']
    folder, tables, selected = context_study(source, good, grouped=grouped, axis_frame=test,
        threshold=saved['threshold'],
        campaign=metadata['campaign'], ls_quality=metadata['split_policy'] == PU_COVERAGE_SPLIT_POLICY)
    flow_direction_view(good, folder, tables, grouped=grouped, axis_frame=test)
    good.groupby('run_number').agg(era=('era', 'first'), observations=('score', 'size'),
        original_ls=('n_ls', 'sum'), flagged_observations=('flagged', 'sum'),
        flag_fraction=('flagged', 'mean'), median_score=('score', 'median'),
        maximum_score=('score', 'max'), median_pileup=('pileup', 'median')).sort_values(
            ['flagged_observations', 'maximum_score'], ascending=False).to_csv(tables/'run_summary.csv')
    for path, digest in protected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Frozen source changed: {path}')
    print(f'Flow status study saved: {folder}; {len(selected)} selected Good intervals; frozen source verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=MAIN_PREDICTIONS)
    source = parser.parse_args().input
    metadata = json.loads((source/'metrics.json').read_text())
    if metadata.get('experiment') == FLOW_MATCHING:
        return flow_study(source, metadata)
    spec, saved, checkpoint = load_checkpoint(source/metadata['checkpoint'])
    reference_model = metadata.get('experiment') == REFERENCE_SCORE
    if reference_model:
        relative = source.resolve().relative_to(PREDICT_OUT.resolve())
        scales_path = SUMMARY_OUT/relative/'scales.csv'
        if not scales_path.is_file():
            scales_path = source/'scales.csv'
        reference = pd.read_csv(scales_path)
        if reference.ME.tolist() != saved['me_names']:
            raise ValueError('Reference ME order differs from its source checkpoint')
        # The checkpoint supplies the Train template, not the reference score's threshold.
        saved = dict(saved, threshold=metadata['threshold'])
    feature_model = spec.KIND == 'moments' and saved['score_mode'] == 'mean'
    if not (reference_model or feature_model) and saved['score_mode'] != 'deviance_max':
        raise ValueError('This study requires 00_ref_score, 01_ae_2feat, 02_ae_gmm, or 03_flow_matching')
    mean_aggregation = feature_model
    grouped = bool(saved.get('ls_grouping'))
    protected = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (checkpoint, source/'scores.parquet', source/'metrics.json')}
    checkpoint_hash = metadata['source_checkpoint_sha256' if reference_model else 'checkpoint_sha256']
    if protected[checkpoint] != checkpoint_hash:
        raise ValueError('Prediction metadata refers to another checkpoint')
    if reference_model and protected[source/'scores.parquet'] != metadata['scores_sha256']:
        raise ValueError('Reference scores differ from the saved snapshot')
    frame = pd.read_parquet(source/'scores.parquet')
    if not grouped:
        from src.dataset.grouping import _recorded_luminosity

        frame = frame.assign(ls_end=frame.ls_number, n_ls=1,
                             recorded_lumi_pb=_recorded_luminosity(frame))
    test = independent_test(frame)
    good = test.loc[campaign_labels(test, metadata['campaign']).eq('Good') & np.isfinite(test.anomaly_score)].copy()
    good['score'] = good.anomaly_score/saved['threshold']
    terms = good[[f'term_{me}' for me in range(len(saved['me_names']))]].to_numpy(float)
    if reference_model:
        scales = reference.normal_MSE_q975.to_numpy(float)
        np.testing.assert_allclose(normalized_max(terms, scales), good.anomaly_score, rtol=1e-12, atol=1e-12)
        terms = terms/scales
        good[[f'term_{me}' for me in range(len(saved['me_names']))]] = terms
    else:
        np.testing.assert_allclose(score_terms(terms, saved), good.anomaly_score, rtol=1e-12, atol=1e-12)
    good['driver_me_index'] = np.nanargmax(terms, axis=1)
    good['driver_ME'] = [saved['me_names'][me] for me in good.driver_me_index]
    order = np.argsort(np.where(np.isfinite(terms), terms, -np.inf), axis=1)
    second = order[:, -2]
    runner_up = terms[np.arange(len(good)), second]
    good['runner_up_ME'] = [saved['me_names'][me] for me in second]
    good['runner_up_score'] = runner_up/saved['threshold']
    good['runner_up_ratio_to_driver'] = runner_up/terms[np.arange(len(good)), good.driver_me_index]
    drivers = good.driver_me_index.to_numpy()
    if not (reference_model or feature_model):
        native_counts = good[[f'native_count_{me}' for me in range(len(saved['me_names']))]].to_numpy(float)
        good['driver_native_count'] = native_counts[np.arange(len(good)), drivers]
        raw = good[[f'term_{me}' for me in range(len(saved['me_names']))]].to_numpy(float)
        good['driver_deviance_per_count'] = raw[np.arange(len(good)), drivers]/good.driver_native_count
    if mean_aggregation:
        good['driver_contribution_percent'] = 100*terms[np.arange(len(good)), drivers]/np.nansum(terms, axis=1)
    folder, tables, selected = context_study(source, good, grouped=grouped,
        axis_frame=test, campaign=metadata['campaign'],
        threshold=saved['threshold'],
        ls_quality=saved.get('split_policy') == PU_COVERAGE_SPLIT_POLICY)
    if mean_aggregation:
        contribution_tables(good, saved, tables)
    else:
        max_driver_tables(good, saved, tables)
    for path, digest in protected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise AssertionError(f'Frozen source changed: {path}')
    print(f'Status study saved: {folder}; {len(selected)} selected Good intervals; frozen source verified')


if __name__ == '__main__':
    main()
