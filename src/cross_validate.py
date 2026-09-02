import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import config

from src.modeling import build_catboost, prepare_catboost_frames


def make_cv() -> StratifiedKFold:
    """Create the project stratified cross-validation scheme."""
    return StratifiedKFold(
        n_splits=config.N_SPLITS,
        shuffle=True,
        random_state=config.SEED,
    )


def evaluate_sklearn_models(X: pd.DataFrame, y: pd.Series, models: dict) -> list[dict]:
    """Evaluate sklearn-compatible pipelines with stratified cross-validation."""
    rows = []
    cv = make_cv()

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
            error_score="raise",
        )
        rows.append({
            "model": name,
            "cv_accuracy_mean": scores.mean(),
            "cv_accuracy_std": scores.std(),
        })
        print(
            f"{name:24s} mean={scores.mean():.4f} "
            f"std={scores.std():.4f} folds={np.round(scores, 4)}"
        )

    return rows


def evaluate_catboost(X: pd.DataFrame, y: pd.Series) -> dict:
    """Evaluate CatBoost manually so native categorical features are preserved."""
    scores = []

    for train_idx, valid_idx in make_cv().split(X, y):
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        X_train_ready, X_valid_ready = prepare_catboost_frames(X_train, X_valid)
        model = build_catboost()
        model.fit(
            X_train_ready,
            y_train,
            cat_features=config.CATEGORICAL_FEATURES,
        )
        predictions = model.predict(X_valid_ready).astype(int).ravel()
        scores.append(accuracy_score(y_valid, predictions))

    scores = np.asarray(scores)
    print(
        f"{'catboost':24s} mean={scores.mean():.4f} "
        f"std={scores.std():.4f} folds={np.round(scores, 4)}"
    )
    return {
        "model": "catboost",
        "cv_accuracy_mean": scores.mean(),
        "cv_accuracy_std": scores.std(),
    }

