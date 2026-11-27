"""Raw-deviance comparison with exactly 16 freely fitted Gaussians per ME."""

from scripts.models.config import GMM_16_DEVIANCE
from scripts.models.model_03_ae_gmm_deviance import KIND, SETTINGS as SOURCE_SETTINGS, build_model


NAME = GMM_16_DEVIANCE
COMPONENTS = 16
REFERENCE_EXPERIMENT = NAME
SETTINGS = dict(SOURCE_SETTINGS, components=COMPONENTS)
