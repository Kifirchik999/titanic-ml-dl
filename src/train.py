from sklearn.base import clone

import config

from src.modeling import build_catboost, prepare_catboost_frames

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

