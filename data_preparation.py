"""Prepare participant-disjoint ExtraSensory phone data for binary classifiers."""
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "ExtraSensory.per_uuid_features_labels"


CHAIN_LABELS = {
    "walking": "label:FIX_walking",
    "outdoors": "label:OR_outside",
    "phone_in_pocket": "label:PHONE_IN_POCKET",
}


def prepare_chain_data(data_dir=DEFAULT_DATA_DIR):
    """Load shared X arrays, aligned label frames (NaN means unknown), and groups.

    Within each split, row i has the same meaning in X, labels, and groups.
    Each integer group indexes the corresponding participant in that split's paths.
    """
    return _load_phone_data(CHAIN_LABELS, data_dir)


def prepare_walking_data(data_dir=DEFAULT_DATA_DIR):
    """Prepare known walking observations using the original notebook split."""
    return _prepare_label_data("label:FIX_walking", "walking", data_dir)


def prepare_phone_in_pocket_data(data_dir=DEFAULT_DATA_DIR):
    """Prepare known phone-in-pocket observations on the walking participant split."""
    return _prepare_label_data("label:PHONE_IN_POCKET", "phone_in_pocket", data_dir)


def prepare_outdoors_data(data_dir=DEFAULT_DATA_DIR):
    """Prepare known outdoor observations on the walking participant split."""
    return _prepare_label_data("label:OR_outside", "outdoors", data_dir)


def _load_phone_data(targets, data_dir):
    data_dir = Path(data_dir)
    participant_paths = sorted(data_dir.glob("*.features_labels.csv.gz"))
    if len(participant_paths) < 2:
        raise ValueError(
            f"At least two participant files are needed in {data_dir}. "
            "Download the ExtraSensory primary feature files first."
        )

    # Match the original notebook's column selection.
    sample_path = participant_paths[0]
    columns = pd.read_csv(sample_path, nrows=0).columns
    feature_cols = [
        column for column in columns
        if column not in {"timestamp", "datetime", "label_source"}
        and not column.startswith("label:")
        and not column.startswith(("watch_acceleration:", "watch_heading:"))
    ]
    label_cols = [column for column in columns if column.startswith("label:")]
    target_cols = list(targets.values())
    missing = set(target_cols).difference(label_cols)
    if missing:
        raise ValueError(f"Missing label columns {sorted(missing)} in {sample_path}")

    test_fraction = 0.2
    rng = np.random.default_rng(42)
    shuffled_indices = rng.permutation(len(participant_paths))
    n_test = min(
        len(participant_paths) - 1,
        int(np.ceil(test_fraction * len(participant_paths))),
    )
    test_paths = [participant_paths[i] for i in shuffled_indices[:n_test]]
    train_paths = [participant_paths[i] for i in shuffled_indices[n_test:]]

    result = {
        "feature_cols": feature_cols,
        "label_cols": label_cols,
        "train_paths": train_paths,
        "test_paths": test_paths,
    }
    for split, paths in (("train", train_paths), ("test", test_paths)):
        features, labels, groups = [], [], []
        for group, path in enumerate(paths):
            participant = pd.read_csv(
                path, usecols=feature_cols + target_cols, dtype=np.float32
            )
            features.append(participant[feature_cols].to_numpy())
            labels.append(participant[target_cols].to_numpy())
            groups.append(np.full(len(participant), group, dtype=np.intp))

        result[f"X_{split}"] = np.concatenate(features)
        result[f"{split}_labels"] = pd.DataFrame(np.concatenate(labels), columns=list(targets))
        result[f"{split}_groups"] = np.concatenate(groups)
    return result


def _prepare_label_data(target, suffix, data_dir):
    """Keep the single-label notebook API and filter only its requested target."""
    result = _load_phone_data({suffix: target}, data_dir)
    for split in ("train", "test"):
        y = result.pop(f"{split}_labels")[suffix]
        known = y.notna().to_numpy()
        result[f"X_{split}_{suffix}"] = result.pop(f"X_{split}")[known]
        result[f"y_{split}_{suffix}"] = y[known].to_numpy(dtype=np.int8)
        result[f"{split}_groups"] = result[f"{split}_groups"][known]
        result[f"{split}_row_indices"] = np.flatnonzero(known)
        result[f"{split}_rows_before_filter"] = len(y)
    return result


def load_data_set(data, set):
    X_train = data[f"X_train_{set}"]
    y_train = data[f"y_train_{set}"]
    X_test = data[f"X_test_{set}"]
    y_test = data[f"y_test_{set}"]

    return X_train, y_train, X_test, y_test
