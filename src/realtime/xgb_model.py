"""Model loading and the trained transaction feature contract."""
import xgboost as xgb

from src import config

from .features import PAYMENT_FORMAT_CODES, XGB_FEATURES


def load_booster(**params):
    model = xgb.Booster(params)
    model.load_model(str(config.XGBOOST_MODEL_PATH))
    if model.feature_names != XGB_FEATURES:
        raise ValueError("XGBoost artifact does not match the trained feature contract")
    return model
