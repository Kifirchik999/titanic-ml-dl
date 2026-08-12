from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

import config


def make_preprocessor() -> ColumnTransformer:
    """Build a reusable numeric/categorical preprocessing pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])
    return preprocessor.set_output(transform="pandas")


def build_sklearn_models() -> dict:
    """Return pipelines that can be evaluated directly with sklearn CV."""
    estimators = {
        "knn": KNeighborsClassifier(**config.KNN_PARAMS),
        "logistic_regression": LogisticRegression(
            **config.LOGREG_PARAMS, random_state=config.SEED
        ),
        "random_forest": RandomForestClassifier(
            **config.RANDOM_FOREST_PARAMS, random_state=config.SEED, n_jobs=-1
        ),
        "lightgbm": LGBMClassifier(
            **config.LIGHTGBM_PARAMS,
            random_state=config.SEED,
            verbosity=-1,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            **config.XGBOOST_PARAMS,
            eval_metric="logloss",
            random_state=config.SEED,
            n_jobs=-1,
        ),
    }

    selected = [name for name in config.MODELS_TO_RUN if name in estimators]
    return {
        name: Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", estimators[name]),
        ])
        for name in selected
    }


def build_catboost() -> CatBoostClassifier:
    """Create CatBoost with the same core settings used in the notebook."""
    return CatBoostClassifier(
        **config.CATBOOST_PARAMS,
        loss_function="Logloss",
        random_seed=config.SEED,
        verbose=False,
        allow_writing_files=False,
    )


def prepare_catboost_frames(train_df, valid_df):
    """Impute fold data while preserving categorical feature names for CatBoost."""
    train_ready = train_df.copy()
    valid_ready = valid_df.copy()

    for column in config.CATEGORICAL_FEATURES:
        train_ready[column] = train_ready[column].fillna("Missing").astype(str)
        valid_ready[column] = valid_ready[column].fillna("Missing").astype(str)

    for column in config.NUMERIC_FEATURES:
        median_value = train_ready[column].median()
        train_ready[column] = train_ready[column].fillna(median_value)
        valid_ready[column] = valid_ready[column].fillna(median_value)

    return train_ready, valid_ready
