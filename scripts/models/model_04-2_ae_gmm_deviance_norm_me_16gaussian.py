"""Whole-ME-normalized comparison using the matching raw 16-Gaussian model."""

from scripts.models.config import GMM_16_DEVIANCE, GMM_16_ME_NORM_DEVIANCE
from scripts.models.model_03_ae_gmm_deviance import KIND, SETTINGS as SOURCE_SETTINGS, build_model


NAME = GMM_16_ME_NORM_DEVIANCE
COMPONENTS = 16
REFERENCE_EXPERIMENT = GMM_16_DEVIANCE
SETTINGS = dict(SOURCE_SETTINGS, components=COMPONENTS, loss_normalization='me')
