"""Shared choices for cached inputs, fixed examples and numbered experiments."""

from pathlib import Path


OUT = Path("output")
PLOTS = OUT / "plots"
METADATA = Path("metadata")

DIALS = OUT / "01_data"
DATASET_OUT = OUT / "02_dataset"
PREFIT_OUT = OUT / "03_models" / "01_prefit"
TRAIN_OUT = OUT / "03_models" / "02_train"
PREDICT_OUT = OUT / "03_models" / "03_predict"
SUMMARY_OUT = OUT / "03_models" / "04_summary"
LOGS_OUT = OUT / "logs"

OMS_DATA = METADATA / "oms"
RR_DATA = METADATA / "rr"
DCS_DATA = METADATA / "json" / "dcs"
MUON_JSON_DATA = METADATA / "json" / "muon"
GOLDEN_JSON_DATA = METADATA / "json" / "golden"

PLOTS_DATASET_OUT = PLOTS / "dataset"
PLOTS_MODEL_OUT = PLOTS / "models"
SLIDES_OUT = PLOTS / "slides"

PROMPT_RECO_PATTERN = r"^/Muon0/Run20\d\d[A-Z]-(?:PromptReco-v\d+|2024CDEReprocessing-v1)/DQMIO$"
EXCLUDED_ERAS = ("2026C",)
EXCLUDE_LOW_PU_JSON = True
# Documented Low-PU / HI-test special runs outside EXCLUDED_ERAS and *_lowPU.json:
# - 2024I HI-test Low-PU (PU ~ 7): 386749, 386753
# - 2026D Low-PU (PU ~ 7): 403863, 403864, 403866
EXCLUDED_LOW_PU_RUNS = (386749, 386753, 403863, 403864, 403866)
IDS = ["dataset", "run_number", "ls_number"]
SEED = 42
PU_COVERAGE_SPLIT_POLICY = 'quality_campaign_ls_pu_holdout_v3'
CAMPAIGNS = ('dcs_rr_muon',)
DEFAULT_CAMPAIGN = CAMPAIGNS[0]
LS_MODES = ('ls_group_1pb', 'ls_no_group')
SPLIT_POLICY = PU_COVERAGE_SPLIT_POLICY
SPECIAL_RUNS = (398902, 398903)

# Fixed historical examples, not training or threshold selections.
REGIONS = {
    "A": (391550, 391670, 391675, 391677, 391682, 391826, 391906, 391953, 392088, 392090),
    "B": (393240,),
    "C": (396727, 396735, 396757, 396763),
    "D": (398902,),
}
EXAMPLES = {"good": (397332,), "bad": (396153, 395723)}
MODEL_MES = (
    "Muons__Isolation__global__relPFIso_R03",
    "Muons__MuonRecoAnalyzer__GlbMuon_Glb_eta",
    "Muons__MuonRecoAnalyzer__GlbMuon_Glb_phi",
    "Muons__MuonRecoAnalyzer__GlbMuon_Glb_pt",
    "Muons__diMuonHistograms__GlbGlbMuon_HM",
    "Muons__diMuonHistograms__GlbGlbMuon_LM",
    "Muons__globalMuons__GeneralProperties__NumberOfMeanRecHitsPerTrack_glb",
    "Muons__standAloneMuonsUpdatedAtVtx__HitProperties__NumberOfValidRecHitsPerTrack_sta",
)
HIT_MES = (
    "Muons__globalMuons__GeneralProperties__NumberOfMeanRecHitsPerTrack_glb",
    "Muons__standAloneMuonsUpdatedAtVtx__HitProperties__NumberOfValidRecHitsPerTrack_sta",
)
ME_SETS = {'8ME': MODEL_MES, '6ME': tuple(name for name in MODEL_MES if name not in HIT_MES)}

REFERENCE_SCORE = "00_ref_score"
TWO_FEATURE_AE = "01_ae_2feat"
GMM_AE = "02_ae_gmm"
FLOW_MATCHING = "03_flow_matching"
MAIN_EXPERIMENT = GMM_AE
DEFAULT_LS_MODE = "ls_group_1pb"
MAIN_PREDICTIONS = PREDICT_OUT / DEFAULT_LS_MODE / MAIN_EXPERIMENT
EXPERIMENTS = {
    TWO_FEATURE_AE: "Mean/std AE using signed eta; no external model inputs",
    GMM_AE: "Masked GMM AE with selected component counts and Input–Predict count deviance",
}


def output_scope(scope, campaign=DEFAULT_CAMPAIGN):
    """Store each LS treatment separately under the single quality campaign."""
    if campaign not in CAMPAIGNS or scope not in LS_MODES:
        raise ValueError('Expected a supported quality campaign and LS mode')
    return Path(scope)


def dials_folder(dataset, run, root=None):
    """Locate one cached DIALS dataset/run without a separate inventory file."""
    root = DIALS if root is None else Path(root)
    return root / dataset.strip("/").replace("/", "__") / str(run)


def cached_runs(root=None):
    """Find dataset/run folders containing Muon histograms, in stable order."""
    root = DIALS if root is None else Path(root)
    rows = []
    for folder in root.glob("*/*"):
        parts = folder.parent.name.split("__")
        if (not folder.is_dir() or not folder.name.isdigit() or int(folder.name) <= 0
                or len(parts) != 3 or not all(parts)
                or not any(path.is_file() for path in folder.glob("Muons__*.parquet"))):
            continue
        rows.append({"dataset": "/" + "/".join(parts), "run_number": int(folder.name)})
    return sorted(rows, key=lambda row: (row["dataset"], row["run_number"]))
