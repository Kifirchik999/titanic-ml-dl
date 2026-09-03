import joblib
from sklearn.base import clone

import config

from src.modeling import build_catboost, prepare_catboost_frames


def fit_final_model(best_name, X, y, X_test, models):
    """Fit the selected model, save it and predict Kaggle test rows."""

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if best_name == "catboost":
        X_ready, X_test_ready = prepare_catboost_frames(X, X_test)

        model = build_catboost()
        model.fit(
            X_ready,
            y,
            cat_features=config.CATEGORICAL_FEATURES,
        )

        joblib.dump(
            {
                "model_name": best_name,
                "model": model,
            },
            config.MODEL_DIR / "best_model.joblib",
        )

        return model.predict(X_test_ready).astype(int).ravel()

    model = clone(models[best_name])
    model.fit(X, y)

    joblib.dump(
        {
            "model_name": best_name,
            "model": model,
        },
        config.MODEL_DIR / "best_model.joblib",
    )

    return model.predict(X_test).astype(int)