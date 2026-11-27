"""Shared choices for cached inputs, fixed examples and numbered experiments."""

from pathlib import Path


OUT = Path("output")
DIALS = Path("data/dials")
PROMPT_RECO_PATTERN = r"^/Muon0/Run20\d\d[A-Z]-PromptReco-v\d+/DQMIO$"
RR_DATA = Path("data/rr")
DCS_DATA = Path("data/dcs")
MUON_JSON_DATA = Path("data/muon_json")
GOLDEN_JSON_DATA = Path("data/golden_json")
IDS = ["dataset", "run_number", "ls_number"]
SEED = 42
PU_COVERAGE_SPLIT_POLICY = 'quality_campaign_ls_pu_holdout_v3'
CAMPAIGNS = ('01_rr_muon', '02_json_dcs_rr_muon', '03_json_golden_rr_all')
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
GMM_MSE = "02_ae_gmm_mse"
GMM_DEVIANCE = "03_ae_gmm_deviance"
GMM_FEATURE_DEVIANCE = "03-1_ae_gmm_deviance_feat"
GMM_ME_NORM_DEVIANCE = "04_ae_gmm_deviance_norm_me"
GMM_16_DEVIANCE = "03-2_ae_gmm_deviance_16gaussian"
GMM_16_ME_NORM_DEVIANCE = "04-2_ae_gmm_deviance_norm_me_16gaussian"
MAIN_EXPERIMENT = GMM_DEVIANCE
DEFAULT_LS_MODE = "ls_group_1pb"
MAIN_PREDICTIONS = OUT / "predict" / DEFAULT_CAMPAIGN / DEFAULT_LS_MODE / MAIN_EXPERIMENT
EXPERIMENTS = {
    TWO_FEATURE_AE: "Mean/std AE using signed eta; no external model inputs",
    GMM_MSE: "Masked GMM AE with selected component counts with bin-normalized Input–Predict MSE",
    GMM_DEVIANCE: "Masked GMM AE with selected component counts with Input–Predict count deviance loss and score",
    GMM_FEATURE_DEVIANCE: "Masked GMM AE trained on standardized Gaussian-parameter MSE and scored with raw histogram deviance",
    GMM_ME_NORM_DEVIANCE: "Masked GMM AE with selected component counts with frozen Good-Train ME-normalized deviance; no bin weights",
    GMM_16_DEVIANCE: "Masked GMM AE with 16 Gaussians per ME and raw Input–Predict count deviance",
    GMM_16_ME_NORM_DEVIANCE: "Masked GMM AE with 16 Gaussians per ME and frozen whole-ME deviance normalization",
}


def output_scope(scope, campaign=DEFAULT_CAMPAIGN):
    """Store each quality definition and LS treatment separately."""
    if campaign not in CAMPAIGNS or scope not in LS_MODES:
        raise ValueError('Expected a supported quality campaign and LS mode')
    return Path(campaign) / scope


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
