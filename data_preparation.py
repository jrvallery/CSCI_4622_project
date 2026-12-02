"""Prepare the same walking train/test data as load_data.ipynb.

Importing this module does not load data. Call prepare_walking_data() to load it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "ExtraSensory.per_uuid_features_labels"


def prepare_walking_data(data_dir=DEFAULT_DATA_DIR):
    """Return walking arrays and split details.

    Keep the original 80/20 participant split with seed 42, the same column
    order, float32 sensor values, and per-split known-walking-label masks.
    """
    data_dir = Path(data_dir)
    participant_paths = sorted(data_dir.glob("*.features_labels.csv.gz"))
    if len(participant_paths) < 2:
        raise ValueError(
            f"At least two participant files are needed in {data_dir}. "
            "Download the ExtraSensory primary feature files first."
        )

    # Match the original notebook's column selection.
    sample_path = next(data_dir.glob("*.csv.gz"))
    columns = pd.read_csv(sample_path, nrows=0).columns
    feature_cols = [
        column for column in columns
        if column not in {"timestamp", "datetime", "label_source"}
        and not column.startswith("label:")
        and not column.startswith(("watch_acceleration:", "watch_heading:"))
    ]
    label_cols = [column for column in columns if column.startswith("label:")]
    walking_col = label_cols.index("label:FIX_walking")

    test_fraction = 0.2
    rng = np.random.default_rng(42)
    shuffled_indices = rng.permutation(len(participant_paths))
    n_test = min(
        len(participant_paths) - 1,
        int(np.ceil(test_fraction * len(participant_paths))),
    )
    test_paths = [participant_paths[i] for i in shuffled_indices[:n_test]]
    train_paths = [participant_paths[i] for i in shuffled_indices[n_test:]]

    def load_split(paths):
        features = []
        labels = []
        for path in paths:
            participant = pd.read_csv(path, usecols=feature_cols + label_cols)
            features.append(participant[feature_cols].to_numpy(dtype=np.float32))
            labels.append(participant[label_cols].to_numpy(dtype=np.float32))
        return np.concatenate(features), np.concatenate(labels)

    X_train, y_train = load_split(train_paths)
    X_test, y_test = load_split(test_paths)
    walk_train = y_train[:, walking_col]
    walk_test = y_test[:, walking_col]
    known_train = ~np.isnan(walk_train)
    known_test = ~np.isnan(walk_test)

    return {
        "X_train_walking": X_train[known_train],
        "y_train_walking": walk_train[known_train].astype(np.int8),
        "X_test_walking": X_test[known_test],
        "y_test_walking": walk_test[known_test].astype(np.int8),
        "feature_cols": feature_cols,
        "label_cols": label_cols,
        "train_paths": train_paths,
        "test_paths": test_paths,
        "train_rows_before_filter": len(walk_train),
        "test_rows_before_filter": len(walk_test),
    }
