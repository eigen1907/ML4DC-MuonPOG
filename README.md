# ML4DC-MuonPOG

Muon0 DQM anomaly detection using cached 2024–2026 per-LS histograms.
Eight Muon MEs are used. The AE models have no OMS inputs; the separate
Flow Matching experiment conditions on per-ME counts and OMS pile-up.

## Run

```bash
uv sync --locked
bash runs/data/muon_cert.sh          # Official Muon and low-PU certification masks
bash runs/all.sh                     # All conditions, grouped and native LS
bash runs/all.sh 02_json_dcs_rr_muon             # One quality campaign
bash runs/all.sh 03_json_golden_rr_all           # Golden JSON and RR quality
bash runs/gmm.sh 01_rr_muon            # Main deviance model only, both LS modes
bash runs/flow_matching.sh            # Flow Matching side experiment, condition 02, both LS modes
bash runs/flow_matching.sh 01_rr_muon 03_json_golden_rr_all  # Other quality campaigns
```

Recipes reuse completed compatible selections, Prefits and models. Logs are
under `output/logs/{campaign}/`. Jobs use the existing `data/dials` cache;
these commands do not fetch DIALS data.

## Good data and physical-run splits

| Campaign | Good LS condition |
|---|---|
| `01_rr_muon` | Offline RR Muon GOOD |
| `02_json_dcs_rr_muon` | DCS-only JSON Pass and RR Muon GOOD |
| `03_json_golden_rr_all` | Official CMS Golden JSON Pass and selected main RR objects all GOOD |

01 has no DCS-only or certification-JSON cut. 03 uses the general CMS Golden
JSON, not the Muon-certified JSON, and does not add a DCS-only cut. The exact
RR component list is saved with every campaign's split metadata. Missing,
NOTSET, STANDBY and EXCLUDED do not satisfy a required GOOD flag. Original
Muon/low-PU masks remain available as context, not as these training conditions.
03 requires Muon, Tracking, Pixel, Strip, CSC, DT, RPC, GEM, L1 Muon, HLT Muon,
Lumi, ECAL, HCAL, EGamma, JetMET, L1T and HLT. Inactive/uncertified Tau and BTag
are excluded. The cached Golden-qualified sample has only two 1 pb groups at
PU < 10, so that operating condition cannot appear in every split.

All three campaigns use PU-balanced physical-run allocation with seed 42.
Good LS may be used from partially qualified runs; any run with an RR Muon BAD
interval stays entirely in Test. OMS LS pile-up is summarized in `<10`, `10–20`,
`20–40`, `40–60`, `≥60`, using recorded luminosity and metadata-only 1 pb groups.
The allocator preserves year quotas and spreads available PU conditions across
roles. This is representative coverage, not equal LS counts in every PU bin;
PU is not a model input and no anomaly score enters the split.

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
campaign. `confusion_matrix.png` and primary metrics use this common Test.

Failed-quality LS inside development runs also enter Test as `same_run_test`.
Their run contains LS used for development, so their metrics are kept separate
from the independent run holdout. `test.png` includes all Test observations.
Only qualified LS enter fitting or Validation; LS are never copied between sets.
The complete Good Validation set monitors training and sets the fixed threshold
at its **95th percentile**; there is no monitoring/calibration subdivision.

Both LS modes use the same run roles. Comparisons against 01 use matching
intervals in the shared blind Test; development runs never enter that comparison.
Split profiles and PU coverage tables are saved under
`output/dataset/{campaign}/pu_coverage/` and `coverage/`.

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
uv run --locked python -m scripts.select_complexity --campaign 01_rr_muon
```

## Models

| Experiment | Input and loss/score |
|---|---|
| `00_ref_score` | Fixed Train Gaussian reference; no neural network |
| `01_ae_2feat` | ME mean/std; standardized feature MSE |
| `02_ae_gmm_mse` | Masked free GMM; Train-bin-normalized Input–Predict MSE |
| `03_ae_gmm_deviance` | Masked free GMM; raw Input–Predict count deviance |
| `04_ae_gmm_deviance_norm_me` | Train ME-normalized deviance; maximum ME score; no bin weights |

`05_flow_matching` is a standalone side experiment, outside `runs/all.sh` and
the AE training/prediction commands. It reuses each selected campaign's physical-run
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
bash runs/plotting/good_runs.sh --input output/predict/02_json_dcs_rr_muon/ls_group_1pb/05_flow_matching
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
03, 04 and Flow Matching include status summaries for Muon detectors,
trigger, tracker, JSON masks and pile-up, using only finite Test scores labeled
Good by that campaign's actual selection: RR Muon for 01, RR Muon + DCS JSON
for 02, and Golden JSON + all 17 required RR items for 03. These are held-out
Good observations, not the training split. Each view is drawn against entries and
on the same full-Test LS timeline, with only Good points shown. LS groups occupy their original LS spans;
sparse Run ticks label the timeline. `summary_training_good.png` displays the
campaign's actual eligibility conditions, not membership in the training split.
Summary labels such as `RPC Fail` combine all non-GOOD states; individual
`status_*.png` plots preserve the exact states. Summary conditions may overlap.
The root `score_over_entries_status.png` and `score_over_ls_status.png` overlay
RR group masks and `PU < 10 or > 70`. `Other Good` means all 17 listed RR items
are GOOD throughout the plotted LS interval and PU is available in [10, 70],
within the campaign-Good Test subset. Each group's
`summary_*.png` highlights its failures against Others. The groups cover all 17 items:

| Group | RR items |
|---|---|
| Muon Reco Fail | Muon |
| EGamma Fail | EGamma |
| JetMET Fail | JetMET |
| Muon Detector Fail | CSC, DT, RPC, GEM |
| Tracker Fail | Pixel, Strip, Tracking |
| Trigger Fail | L1 Muon, HLT Muon, L1T, HLT |
| Calorimeter Fail | ECAL, HCAL |
| Lumi Fail | Lumi |

JSON remains a separate detail view. `summary_json.png` keeps the three independent masks,
drawn Golden → Muon → DCS so smaller overlapping sets remain visible. Their
cached snapshots are not assumed to be strictly nested. `summary_pileup.png`
retains the detailed PU/2026C categories. Group counts overlap and must not be added.
Scatter legends show category names without counts; counts remain in the saved tables.
Status legends use four columns (at most two rows). Driver legends use three
columns, expanding to four when needed to retain all MEs within two rows;
Global pT is green and Global phi is cyan.
Entries-versus-score views omit the isolated Run 398647 / LS 36–38 observation
(four Global Muon eta entries when grouped) for display only. Its scores, LS
timeline points and evaluation remain included.
`PU < 10` and `PU > 70` are display categories, not detector-quality cuts.
The PU > 70 boundary is not based on symmetry about a Run 3 mean of 40;
recent nominal conditions are closer to 60–65.

```text
output/plots/{campaign}/{ls_mode}/{experiment}/
  study_case/{flagged_*,non_flagged_*}/
  score_over_entries_label.png   all campaign quality categories together
  score_over_entries_label/      each campaign quality category separately
  score_over_entries_status.png  combined status summary, campaign-Good Test only
  score_over_entries_status/     status_*, summary_{group}, summary_training_good
  score_over_ls_label.png        all quality categories, logarithmic score
  score_over_ls_label/           each category, logarithmic score on the LS timeline
  score_over_ls_status.png       campaign-Good status summary on the LS timeline
  score_over_ls_status/          campaign-Good statuses at the full-Test LS positions
  score_distribution.png        logarithmic score distribution, by campaign label
  score_over_entries_driver.png  dominant ME on all Test; AE/reference models only
  score_over_ls_driver.png       the same drivers on the full LS timeline
  loss.png
  confusion_matrix.png
```

Study CSVs remain under the corresponding prediction directory's
`good_run_study/`. Statistical `checks/`, overview and other-groups plots are
not generated. Saved model scores and thresholds are unchanged by plotting.
Selected interval tables, status views and Flow NLL-direction plots use
campaign-Good Test observations. Label and driver plots retain all scored Test
observations.

The two `*_label/` directories, confusion matrix and score distribution use each
campaign's actual quality requirements:

| Campaign | Labels |
|---|---|
| 01 | Good, RR Muon Bad |
| 02 | Good, DCS JSON Bad, RR Muon Bad |
| 03 | Good, Golden JSON Bad, RR (all required) Bad |

Good means all campaign requirements pass. RR failure takes priority over JSON
failure when both occur. Display `Bad` includes non-GOOD or missing required RR
states and exclusion from a required JSON; original metadata are preserved.
03 keeps all 17 required RR items. The confusion matrix retains the independent
common-Test cohort. Saved numerical evaluations retain their original operational
RR-Muon/DCS labels; plotting does not change stored scores or model thresholds.
Study CSVs keep `campaign_quality_label` alongside the original operational
`quality_label` where applicable, so the two classifications can be distinguished.

Raw deviance/Pearson p-values are diagnostics only: sparse counts, prediction
error and inter-ME correlations prevent an automatic detector-quality probability
interpretation. Weighted deviance scores are not chi-square statistics.

`uv run --locked python -m scripts.plotting.slides` writes the two status-slide
figures to `output/plots/slides/`. Coverage counts use cached native LS with
positive Global Muon eta entries and one processing per run; 2025 is the previous
sample. The quality example shows the saved Validation/Test assignment in run 402472.

## Files

```text
data/
  dials/              cached DIALS histograms
  rr/                 Offline RR LS status intervals, comments and causes
  dcs/                original annual DCS-only masks
  muon_json/          original Muon and low-PU masks for context
  golden_json/        official CMS Golden masks; source URLs/hashes
  oms/                cached LS luminosity and pile-up
scripts/
  data/               metadata, cached data and run/LS grouping
  models/             preprocessing, GMM selection, networks and numbered models
  train.py            fit and calibrate one model
  predict.py          frozen inference on cached data
  evaluate_gmm.py     evaluation and reference-only baseline
  plotting/           score, ME, component and metadata figures
runs/                 short bash recipes
output/
  {dataset,model,predict,plots}/{campaign}/
    complexity/       selection artifacts where applicable
    {ls_group_1pb,ls_no_group}/{experiment}/
  dataset/prefit/     content-identified fixed/free Prefit cache
  logs/               progress and experiment logs
```

Raw data and generated results are ignored by Git. Metadata and plotting recipes
are under `runs/data/` and `runs/plotting/`; models can also be run individually
with `runs/train.sh` and `runs/predict.sh`. No batch framework or model deployment
is part of this project.
