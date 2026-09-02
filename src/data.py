from pathlib import Path

import pandas as pd

import config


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

