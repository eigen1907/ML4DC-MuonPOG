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
OMS_LS_DATA = OMS_DATA / "ls"
OMS_RUNS_DATA = OMS_DATA / "runs"
RR_DATA = METADATA / "rr"
DCS_DATA = METADATA / "json" / "dcs"
MUON_JSON_DATA = METADATA / "json" / "muon"
GOLDEN_JSON_DATA = METADATA / "json" / "golden"
SPECIAL_JSON_DATA = METADATA / "json" / "special"
EXCLUSIONS_DATA = METADATA / "exclusions.json"

PLOTS_DATASET_OUT = PLOTS / "dataset"
PLOTS_MODEL_OUT = PLOTS / "models"
SLIDES_OUT = PLOTS / "slides"

PROMPT_RECO_PATTERN = r"^/Muon0/Run20\d\d[A-Z]-(?:PromptReco-v\d+|2024CDEReprocessing-v1)/DQMIO$"
IDS = ["dataset", "run_number", "ls_number"]
SEED = 42
CAMPAIGNS = ('dcs_rr_muon',)
DEFAULT_CAMPAIGN = CAMPAIGNS[0]
LS_MODES = ('ls_group_1pb', 'ls_no_group')
SPLIT_POLICY = 'quality_campaign_ls_random_muon6_v1'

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
