import joblib

import config

from src.features import create_features


def load_model():
    """Load saved model artifact."""
    return joblib.load(config.MODEL_DIR / "best_model.joblib")


def predict(test):
    """Generate predictions using the saved model."""
    artifact = load_model()

    model = artifact["model"]

    test = create_features(test)
    X_test = test[config.FEATURES].copy()

    return model.predict(X_test).astype(int)