"""Compare Gaussian-parameter MSE training with the same raw-deviance scoring."""

from scripts.models.config import GMM_DEVIANCE, GMM_FEATURE_DEVIANCE
from scripts.models.model_03_ae_gmm_deviance import KIND, SETTINGS as SOURCE_SETTINGS, build_model


NAME = GMM_FEATURE_DEVIANCE
REFERENCE_EXPERIMENT = GMM_DEVIANCE
CREATE_REFERENCE = False
SETTINGS = dict(SOURCE_SETTINGS, training_loss='gaussian_feature_mse')
