"""Ensemble learning model training scripts (Bagging, Boosting, Stacking, XGBoost, CatBoost)."""

from .adaboost_classifier import MODEL_ID as ADABOOST_MODEL_ID
from .adaboost_classifier import train_and_export as train_adaboost_classifier
from .bagging_classifier import MODEL_ID as BAGGING_MODEL_ID
from .bagging_classifier import train_and_export as train_bagging_classifier
from .catboost_categorical import MODEL_ID as CATBOOST_CAT_MODEL_ID
from .catboost_categorical import train_and_export as train_catboost_categorical
from .catboost_numeric import MODEL_ID as CATBOOST_NUM_MODEL_ID
from .catboost_numeric import train_and_export as train_catboost_numeric
from .gradient_boosting_classifier import MODEL_ID as GBOOST_MODEL_ID
from .gradient_boosting_classifier import train_and_export as train_gradient_boosting_classifier
from .random_forest_classifier import MODEL_ID as RF_MODEL_ID
from .random_forest_classifier import train_and_export as train_random_forest_classifier
from .stacking_classifier import MODEL_ID as STACKING_MODEL_ID
from .stacking_classifier import train_and_export as train_stacking_classifier
from .xgboost_classifier import MODEL_ID as XGBOOST_MODEL_ID
from .xgboost_classifier import train_and_export as train_xgboost_classifier

__all__ = [
    "ADABOOST_MODEL_ID",
    "BAGGING_MODEL_ID",
    "CATBOOST_CAT_MODEL_ID",
    "CATBOOST_NUM_MODEL_ID",
    "GBOOST_MODEL_ID",
    "RF_MODEL_ID",
    "STACKING_MODEL_ID",
    "XGBOOST_MODEL_ID",
    "train_adaboost_classifier",
    "train_bagging_classifier",
    "train_catboost_categorical",
    "train_catboost_numeric",
    "train_gradient_boosting_classifier",
    "train_random_forest_classifier",
    "train_stacking_classifier",
    "train_xgboost_classifier",
]
