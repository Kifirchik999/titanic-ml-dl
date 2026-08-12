from pathlib import Path

SEED = 944
TARGET = "Survived"
N_SPLITS = 5

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
OUTPUT_DIR = Path("outputs")

FEATURES = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
    "FamilySize", "IsAlone", "Title", "CabinKnown", "FarePerPerson"
]

NUMERIC_FEATURES = [
    "Pclass", "Age", "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "CabinKnown", "FarePerPerson"
]

CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]

MODELS_TO_RUN = [
    "knn",
    "logistic_regression",
    "random_forest",
    "catboost",
    "lightgbm",
    "xgboost",
]

KNN_PARAMS = {
    "n_neighbors": 5,
    "weights": "uniform",
    "p": 2,
}

LOGREG_PARAMS = {
    "max_iter": 1000,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
}

CATBOOST_PARAMS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.05,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 5,
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
}
