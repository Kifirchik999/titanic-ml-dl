import pandas as pd
import config
from src.data import load_data
from src.features import create_features
from src.modeling import (
    build_sklearn_models
)
from src.cross_validate import (
    evaluate_sklearn_models,
    evaluate_catboost,
)
from src.train import fit_final_model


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
