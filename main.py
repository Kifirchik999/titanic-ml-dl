from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import config
from src.features import create_features
from src.modeling import (
    build_catboost,
    build_sklearn_models,
    prepare_catboost_frames,
)


def resolve_data_path(configured_path: Path, kaggle_name: str) -> Path:
    """Use the configured local path or the standard Kaggle competition path."""
    if configured_path.exists():
        return configured_path

    kaggle_path = Path("/kaggle/input/competitions/titanic") / kaggle_name
    if kaggle_path.exists():
        return kaggle_path

    raise FileNotFoundError(
        f"File not found: {configured_path}. Put Titanic data into data/ "
        f"or run inside the Kaggle Titanic environment."
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Titanic train and test data."""
    train_path = resolve_data_path(config.TRAIN_PATH, "train.csv")
    test_path = resolve_data_path(config.TEST_PATH, "test.csv")
    return pd.read_csv(train_path), pd.read_csv(test_path)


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


def fit_final_model(best_name, X, y, X_test, models):
    """Fit the selected model on all training data and predict Kaggle test rows."""
    if best_name == "catboost":
        X_ready, X_test_ready = prepare_catboost_frames(X, X_test)
        model = build_catboost()
        model.fit(X_ready, y, cat_features=config.CATEGORICAL_FEATURES)
        return model.predict(X_test_ready).astype(int).ravel()

    model = clone(models[best_name])
    model.fit(X, y)
    return model.predict(X_test).astype(int)


def main() -> None:
    """Run preprocessing, cross-validation, final training and submission creation."""
    train, test = load_data()
    train = create_features(train)
    test = create_features(test)

    X = train[config.FEATURES].copy()
    y = train[config.TARGET].copy()
    X_test = test[config.FEATURES].copy()

    models = build_sklearn_models()
    rows = evaluate_sklearn_models(X, y, models)

    if "catboost" in config.MODELS_TO_RUN:
        rows.append(evaluate_catboost(X, y))

    results = (
        pd.DataFrame(rows)
        .sort_values("cv_accuracy_mean", ascending=False)
        .reset_index(drop=True)
    )

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = config.OUTPUT_DIR / "results.csv"
    results.to_csv(results_path, index=False)

    best_name = results.iloc[0]["model"]
    best_score = results.iloc[0]["cv_accuracy_mean"]
    predictions = fit_final_model(best_name, X, y, X_test, models)

    submission = pd.DataFrame({
        "PassengerId": test["PassengerId"].astype(int),
        "Survived": predictions,
    })
    submission_path = config.OUTPUT_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)

    print("\nFinal results:")
    print(results.to_string(index=False))
    print(f"\nBest model by {config.N_SPLITS}-fold CV: {best_name}")
    print(f"CV accuracy: {best_score:.4f}")
    print(f"Saved: {results_path}")
    print(f"Saved: {submission_path}")


if __name__ == "__main__":
    main()
