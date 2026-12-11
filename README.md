# ML4DC-MuonPOG

Muon0 DQM anomaly detection using cached 2024–2026 per-LS histograms.
Eight Muon MEs are used. The AE models have no OMS inputs; the separate
Flow Matching experiment conditions on per-ME counts and OMS pile-up.

## Run

```bash
uv sync --locked
bash scripts/fetch/metadata.sh muon     # Official annual nominal-pp Muon masks (metadata/json/muon/)
bash scripts/fetch/metadata.sh special  # Official special-operation masks: lowPU, lowE, RefToRef_PU7 (metadata/json/special/)
bash scripts/fetch/metadata.sh oms_runs # Official OMS run-level attributes (metadata/oms/runs/{year}.csv)
bash scripts/dataset.sh --plots         # Build filtered, split, and grouped datasets (output/02_dataset/) + dataset plots
bash scripts/run_all.sh                 # Full pipeline (dataset -> prefit -> all 4 models -> run reports)
bash scripts/models/ae_gmm.sh           # Main 02_ae_gmm (+ 00_ref_score) only, both LS modes
bash scripts/models/flow_matching.sh    # Flow Matching side experiment (03_flow_matching), both LS modes
bash scripts/plots/run_reports.sh       # Muon-6 Fail & Golden-JSON peak tables + 1-slide-per-run Muon PDFs
```

Recipes reuse completed compatible selections, Prefits and models. Logs are
under `output/logs/`. Jobs use the existing `output/01_data` and `metadata/` caches
(`PromptReco` plus `Run2024{C,D,E}-2024CDEReprocessing-v1`, applying official CAF/OMS
exclusions declared in `metadata/exclusions.json` and DCS-only JSON as the first LS
filter); these commands do not fetch DIALS data.

## Good data and physical-run splits

| Campaign | Operational Good LS | Development (`Train / Val / Complexity`) qualification |
|---|---|---|
| `dcs_rr_muon` | DCS-only JSON Pass (1st LS filter) and Offline RR Muon GOOD | Operational Good **and** Muon-6 (`L1T, L1T Muon, DT, RPC, GEM, CSC`) all GOOD |

Missing, NOTSET, STANDBY and EXCLUDED do not satisfy GOOD.
Golden JSON, Muon/low-PU JSON, and detector/L1T RR flags remain available as diagnostic context.

Eligible clean runs are partitioned by a **uniform random physical-run split** (`SEED = 42`, no PU balancing).
Any run containing an RR Muon BAD interval or a `>= 1 pb^-1` Muon-6 Fail segment remains entirely in
`common_test` (`Independent Test`). Short (`< 1 pb^-1`) failed-quality fragments inside development runs
enter `same_run_test`, keeping `complexity_*`, `train`, and `validation` 100% free of Muon-6 Fail LS.

| Role | Approximate fraction of eligible Good runs |
|---|---:|
| GMM complexity fitting | 16% |
| GMM complexity evaluation | 4% |
| Anomaly Train | 40% |
| Anomaly Validation | 20% |
| Anomaly Test Good | 20% |

A shared blind Test pool is fixed first using the broad RR-Muon campaign's
PU-balanced allocation. Each stricter campaign allocates its remaining eligible
runs to complexity fitting/evaluation, Train and Validation in 20/5/50/25% ratios.
Additional ineligible runs enter Test, so final percentages are approximate.
`common_test` identifies the same independent physical-run holdout in every
campaign. Primary numerical comparison metrics retain this common Test;
`confusion_matrix.png` uses the complete Test sample, matching the score distribution.

Failed-quality LS inside development runs also enter Test as `same_run_test`.
Their run contains LS used for development, so their metrics are kept separate
from the independent run holdout. `test.png` includes all Test observations.
Only qualified LS enter fitting or Validation; LS are never copied between sets.
The complete Good Validation set monitors training and sets the fixed threshold
at its **95th percentile**; there is no monitoring/calibration subdivision.

Both LS modes use the same run roles. Comparisons against 01 use matching
intervals in the shared blind Test; development runs never enter that comparison.
Split profiles and PU coverage tables are saved under
`output/02_dataset/pu_coverage/` and `output/02_dataset/{ls_mode}/coverage/`.

## LS grouping and Gaussian complexity

Both modes use the same physical-run roles:

- `ls_no_group`: each original positive-eta LS is one observation.
- `ls_group_1pb`: sum consecutive LS until OMS recorded luminosity reaches
  1 pb^-1. Groups never cross run, processing, missing-LS, role or native
  quality/status boundaries. A short tail joins the previous group; a whole
  segment below 1 pb^-1 is excluded and counted in the grouping summary.

Gaussian counts are chosen independently for each quality campaign on 1 pb^-1
observations, then shared with its native-LS experiment. Only complexity-fitting
runs build the reference that initializes LS fits. On each independent
complexity-evaluation observation, counts are randomly split 80/20: the mixture
is freely fitted to 80%, and the remaining 20% evaluates predictive deviance.
Three frozen count splits are reused for every K. This inner count split does
not change the disjoint 16%/4% physical-run allocation. No evaluation count enters
the reference pool, and no AE Train/Validation/Test observation enters selection.
Selection uses up to 512 groups per role, balanced across runs and entry quantiles.
Those samples also retain at least one observation per populated PU
bin, so the sampling limit cannot silently remove a rare operating condition.

For every ME, all **K = 2, 4, 8, 16, 32** are evaluated; the scan is capped at 32.
There is no early stopping or one-standard-error simplification: the selected K
is the **exact minimum** run-averaged held-out deviance / entry. Exact ties use
the smaller K. Repeated count splits are averaged per observation before giving
each physical run equal weight. Error bars remain descriptive only.
The same cached count folds and fitting budgets are used for every K; finite
optimization is not proof of global convergence. Selection data never train the
AE, calibrate its threshold or enter final Test.

```bash
bash scripts/models/prefit.sh
```

## Models

| Experiment | Input and loss/score |
|---|---|
| `00_ref_score` | Fixed Train Gaussian reference; no neural network |
| `01_ae_2feat` | ME mean/std; standardized feature MSE |
| `02_ae_gmm` | Masked free GMM; raw Input–Predict count deviance |
| `03_flow_matching` | Conditional histogram Flow Matching; typicality score `abs(NLL - mean Good-Validation NLL)` |

`03_flow_matching` is a standalone side experiment separate from the AE
training/prediction CLI. It reuses each selected campaign's physical-run
roles in both LS modes (condition 02 by default). All 980 native bins are retained: fixed ID-seeded uniform
dequantization, `log1p`, and Train-only standardization. Conditions are the eight
visible-bin count sums (log-transformed) and recorded-luminosity-weighted OMS PU.
No Gaussian Prefit or compressed ME moments enter this model.

The conditional Flow Matching velocity model has two 256-node SiLU layers.
Training allows up to 200 epochs, with patience 15 and the lowest Validation-loss
weights retained. Patience resets after a relative improvement of at least 0.01%;
smaller strict minima are still saved. The history records whether early stopping
or the epoch cap ended training.
Training uses velocity MSE; likelihood uses a data-to-Gaussian ODE with an exact
Jacobian trace and a checked integration step count. The score is
`abs(NLL - mean Good-Validation NLL)`, inspired by the typicality statistic in
[arXiv:2505.00632, section 3.4](https://arxiv.org/html/2505.00632v2#S3.SS4).
Its fixed threshold is the 95th percentile of the same complete Good Validation
set. Raw transformed-space NLL and continuous dequantized-count NLL are retained;
neither is an exact discrete-count probability or a detector-quality p-value.
Standard Test and status plots inspect remaining entries/PU dependence.
There is no unique ME contribution decomposition for this joint flow.
RR-status, PU and training-quality views use the same layout as the GMM studies.
`nll_direction.png` distinguishes NLL above/below
the Validation mean; both can trigger the absolute-deviation score. These context
associations do not establish detector faults. No AE residual or ME-driver share
is assigned to the joint Flow score. To redraw this study without training:

```bash
bash scripts/plots/replot_model.sh good_runs --input output/03_models/03_predict/ls_group_1pb/03_flow_matching
```

Each GMM ME uses its selected number of weights, means and log-sigmas. Train-only
references initialize free LS Prefits; minimum sigma is 1/sqrt(12) native bin.
Effective Prefit batches bound the LS/bin/Gaussian tensor size for large K;
the number of optimization steps per LS stays unchanged. Feature scaling uses
small row chunks while preserving the original Prefit parameters.
The AE hides one ME and predicts it from the others, using hidden layers 64→8→64
and eight visibility indicators. Architectures, losses and calibration procedures
are shared across quality campaigns. Complexity selection references and the
final AE's Train-only initialization are separate fitted objects.
All four models (`00_ref_score`, `01_ae_2feat`, `02_ae_gmm`, `03_flow_matching`)
generate symmetric score views over the independent held-out Test runs
(excluding `same_run_test` fragments from development runs). HLT and HLT Muon
are excluded from trigger and status plots.

| Group | RR items |
|---|---|
| Muon Detector Fail | CSC, DT, RPC, GEM |
| Trigger Fail | L1T, L1T Muon |
| Tracker Fail | Pixel, Strip, Tracking |
| Calorimeter Fail | ECAL, HCAL |
| EGamma Fail | EGamma |
| JetMET Fail | JetMET |
| Lumi Fail | Lumi |

For a direct comparison, render `ls_group_1pb` before `ls_no_group`.
Non-grouped `score_vs_*` figures reuse the matching grouped PNG's Score range.
Entries figures use a logarithmic x range of 0.1–100,000;
LS figures retain their own Run coordinates.
Points outside the displayed range remain in the saved predictions and evaluations.
`PU < 10` and `PU > 70` are display categories, not detector-quality cuts.
The PU > 70 boundary is not based on symmetry about a Run 3 mean of 40;
recent nominal conditions are closer to 60–65.

```text
output/plots/models/{ls_mode}/{experiment}/
  loss.png                              training/validation loss (NN models)
  confusion_matrix.png                  independent Test flag fractions by label
  score_distribution.png                logarithmic score distribution by label
  score_vs_ls/
    by_label.png                        all independent Test quality categories together
    by_label_good_only.png              Good independent Test only
    by_label_bad_only.png               non-Good categories only (Muon Bad, Muon NOTSET)
    by_driver_me.png                    dominant ME driver (AE and reference models)
    good_all_subsystems.png             Test Good overview: All Good + subsystem/PU failures
    good_all_good_only.png              Test Good: strictly All Good only
    good_l1t_and_muon_detectors.png     Test Good: Gray Others + L1T, L1T Muon, DT, GEM, RPC, CSC Fail
    good_by_subsystem/                  muon_detectors, trigger, tracker, calorimeter, egamma, jetmet, json_masks, pileup[, nll_direction]
    good_by_rr_state/                   exact RR states (Good/Bad/Standby/Excluded) for multi-state components
  score_vs_entries/                     exact mirror of score_vs_ls/ against Global Muon eta Entries
  study_case/                           (02_ae_gmm) nonempty high-statistics Input–Predict examples
```

Study CSVs and evaluation summaries are saved under
`output/03_models/04_summary/{ls_mode}/{experiment}/`. Saved model scores and
thresholds under `03_predict/` remain untouched by plotting.
The confusion matrix, score distribution, and `by_label*` plots use the
DCS-filtered RR Muon classification (`Good`, `Muon NOTSET`, `Muon Bad`) on
independent Test runs.

Good means all campaign requirements pass. RR failure takes priority over JSON
failure when both occur. Display `Bad` includes non-GOOD or missing required RR
states and exclusion from a required JSON; original metadata are preserved.
03 keeps all 17 required RR items. The confusion matrix uses all Test observations,
including additional and same-run diagnostic intervals, matching the distribution.
Saved numerical evaluations retain their original operational
RR-Muon/DCS labels; plotting does not change stored scores or model thresholds.
Study CSVs keep `campaign_quality_label` alongside the original operational
`quality_label` where applicable, so the two classifications can be distinguished.

Raw deviance/Pearson p-values are diagnostics only: sparse counts, prediction
error and inter-ME correlations prevent an automatic detector-quality probability
interpretation. Weighted deviance scores are not chi-square statistics.

`bash scripts/plots/slides.sh` (`uv run --locked python -m src.plotting.slides.slides`) writes dataset, LS-selection,
Gaussian-count selection and Prefit illustrations to `output/plots/slides/figures/`.
Coverage counts use cached native LS with
positive Global Muon eta entries and one processing per run; 2025 is the previous
sample. The quality example shows the saved Validation/Test assignment in run 402472.
The Prefit figures show cached DiMuon LM, Global Muon eta and pT fits from
run 397332, LS 1356–1360. The parameter plot uses DiMuon LM: eight Gaussians and
24 raw features (weights, rescaled-axis means and log-widths). The pT display
ends at 80 GeV; fitting and normalization retain every native bin.
They reuse the existing selected-K model; the 16-Gaussian comparison has 384 total features.
The slide selection axis uses `⟨Deviance⟩` as shorthand for the equal-run mean
deviance per entry; the underlying selection calculation is unchanged.
`model_architecture.png` and its SVG show the adaptive Masked GMM AE's feature
flow: 372 → 64 → 8 → 64 → 372. One hidden ME and its predicted block are highlighted.
Auxiliary mask flags are omitted from this illustration; the actual first
linear layer still takes 380 values (372 features plus eight visibility flags).
`model_objective.png` and its SVG show the separate original-histogram target,
decoded expected counts and raw count-deviance batch loss. Each training
observation masks one randomly selected observed ME; inference instead takes the
maximum over all observed MEs. The observed bin sum scales the predicted shape
to expected counts; it is not a predicted total or an AE input condition.

## Files

```text
metadata/
  exclusions.json               official CAF/OMS exclusion policy (eras, special masks, OMS modes)
  json/
    dcs/                        original annual DCS-only masks
    golden/                     official CMS Golden masks; source URLs/hashes
    muon/                       official annual nominal-pp Muon masks; source URLs/hashes
    special/                    official special-operation masks (lowPU, lowE, RefToRef_PU7)
  oms/
    ls/{year}.csv               OMS per-LS delivered/recorded luminosity and pile-up
    runs/{year}.csv             OMS per-run attributes (l1_hlt_mode, era, physics_flag, etc.)
  rr/{year}/                    runs.csv + 17 active Offline RR component CSVs (start, end, status, comment)
src/
  config.py                     shared paths, split policy, ME list and model registry
  fetch/                        dials.py & metadata.py collectors (DIALS, CAF JSON, OMS, RR)
  dataset/                      metadata_io, loader, splits, grouping and cached dataset builder
  prefit/                       Gaussian K selection (complexity.py), fixed/free Prefit and bin statistics
  models/                       specs/ (model_00..03), core, networks, preprocessing, train/predict/evaluate/flow
  plotting/
    dataset/                    luminosity.py, coverage.py
    models/                     scores.py, good_runs.py, study_cases.py
    slides/                     run_reports.py, slides.py, mes.py
scripts/
  fetch/                        dials.sh, metadata.sh (dcs|golden|muon|special|oms|oms_runs|rr)
  dataset.sh                    build filtered/split/grouped datasets (+ --plots)
  models/                       prefit.sh, ae_2feat.sh, ae_gmm.sh, flow_matching.sh
  plots/                        replot_model.sh, run_reports.sh, slides.sh
  run_all.sh                    end-to-end pipeline
output/
  01_data/                      cached DIALS 1D histograms
  02_dataset/                   pu_coverage/, {ls_group_1pb,ls_no_group}/{ls_splits.parquet,tensors.npz,metadata.json,coverage/}
  03_models/
    01_prefit/                  complexity/, content-identified fixed/free Prefit caches
    02_train/                   {ls_group_1pb,ls_no_group}/{experiment}/model.pt
    03_predict/                 {ls_group_1pb,ls_no_group}/{experiment}/{scores.parquet,metrics.json}
    04_summary/                 {ls_group_1pb,ls_no_group}/{experiment}/{summary.csv,scales.csv,cases.csv,good_run_study/,run_reports/}
  plots/
    dataset/                    {ls_group_1pb,ls_no_group}/coverage/, luminosity/
    models/                     {ls_group_1pb,ls_no_group}/{experiment}/, complexity/
    slides/                     figures/, materials/, mes/, run_reports/
  logs/                         run logs (*.log) and text notes (notes/*.txt)
```

Raw DIALS data and generated `output/` artifacts are ignored by Git, while compact plain-CSV/JSON
`metadata/` snapshots are tracked in the repository. Individual stages
can be invoked via `scripts/fetch/`, `scripts/dataset.sh`, `scripts/models/`,
and `scripts/plots/`. No batch framework or model deployment is part of this project.
