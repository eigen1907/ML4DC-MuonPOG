"""Masked GMM AE trained on whole-ME-normalized count deviance."""

from scripts.models.config import GMM_ME_NORM_DEVIANCE
from scripts.models.model_03_ae_gmm_deviance import KIND, SETTINGS as SOURCE_SETTINGS, build_model


NAME = GMM_ME_NORM_DEVIANCE
SETTINGS = dict(SOURCE_SETTINGS, loss_normalization='me')
