from pathlib import Path

import yaml


with open("config.yaml", "r", encoding="utf-8") as file:
    cfg = yaml.safe_load(file)


SEED = cfg["seed"]
TARGET = cfg["target"]
N_SPLITS = cfg["n_splits"]

TRAIN_PATH = Path(cfg["paths"]["train"])
TEST_PATH = Path(cfg["paths"]["test"])
OUTPUT_DIR = Path(cfg["paths"]["output"])
MODEL_DIR = Path(cfg["paths"]["model_dir"])

FEATURES = cfg["features"]["all"]
NUMERIC_FEATURES = cfg["features"]["numeric"]
CATEGORICAL_FEATURES = cfg["features"]["categorical"]

MODELS_TO_RUN = cfg["models_to_run"]

KNN_PARAMS = cfg["models"]["knn"]
LOGREG_PARAMS = cfg["models"]["logistic_regression"]
RANDOM_FOREST_PARAMS = cfg["models"]["random_forest"]
CATBOOST_PARAMS = cfg["models"]["catboost"]
LIGHTGBM_PARAMS = cfg["models"]["lightgbm"]
XGBOOST_PARAMS = cfg["models"]["xgboost"]