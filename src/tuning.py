from sklearn.model_selection import RandomizedSearchCV
from src.cross_validate import make_cv
from pathlib import Path

import yaml
import config
from src.modeling import build_sklearn_models


def tune_xgboost(X, y):
    param_distributions = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    }

    models = build_sklearn_models()
    model = models["xgboost"]

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="accuracy",
        cv=make_cv(),
        random_state=config.SEED,
        n_jobs=-1,
    )

    search.fit(X, y)

    print(f"Best CV accuracy: {search.best_score_:.4f}")
    print("Best parameters:")
    print(search.best_params_)

    save_best_params(search.best_params_)
    print("Best parameters saved to config.yaml")

    return search.best_params_


def save_best_params(best_params):
    """Save tuned XGBoost parameters to config.yaml."""

    config_path = Path(__file__).resolve().parents[1] / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    clean_params = {
        key.replace("model__", ""): value
        for key, value in best_params.items()
    }

    cfg["models"]["xgboost"].update(clean_params)

    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            cfg,
            file,
            sort_keys=False,
            allow_unicode=True,
        )