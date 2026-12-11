"""Prepare participant-disjoint ExtraSensory phone data for the model notebooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "ExtraSensory.per_uuid_features_labels"


CHAIN_LABELS = {
    "walking": "label:FIX_walking",
    "outdoors": "label:OR_outside",
    "phone_in_pocket": "label:PHONE_IN_POCKET",
}

# Feature-name prefixes for each phone sensor group (170 phone features in total).
SENSOR_GROUPS = {
    "Accelerometer": ("raw_acc:",),                                  # 26
    "Gyroscope": ("proc_gyro:",),                                    # 26
    "Magnetometer": ("raw_magnet:",),                                # 31
    "Location": ("location:", "location_quick_features:"),           # 17
    "Phone state": ("discrete:", "lf_measurements:"),                # 42: app/battery/ringer/wifi,
                                                                     # time of day, light, pressure, ...
    "Audio": ("audio_naive:", "audio_properties:"),                  # 28
}

# The sensor sets every model is compared on (from the project plan). "Motion
# sensors" means accelerometer, gyroscope, and magnetometer.
SENSOR_SETS = {
    "Accelerometer only": ["Accelerometer"],
    "Accelerometer and gyroscope": ["Accelerometer", "Gyroscope"],
    "Motion sensors and location": ["Accelerometer", "Gyroscope", "Magnetometer", "Location"],
    "Motion sensors and phone state": ["Accelerometer", "Gyroscope", "Magnetometer", "Phone state"],
    "All phone features": list(SENSOR_GROUPS),
}


def sensor_set_columns(feature_cols, sensor_sets=SENSOR_SETS):
    """Map each sensor set name to the positions of its columns in feature_cols."""
    columns = {}
    for name, groups in sensor_sets.items():
        prefixes = tuple(prefix for group in groups for prefix in SENSOR_GROUPS[group])
        columns[name] = [i for i, column in enumerate(feature_cols) if column.startswith(prefixes)]
    return columns


def split_validation_participants(groups, fraction=0.2, seed=42):
    """Split training rows into fitting and validation participants.

    Every notebook calls this with the same groups, so all models are tuned on
    the same validation participants. Returns (fit_index, validation_index).
    """
    participants = np.unique(groups)
    rng = np.random.default_rng(seed)
    n_validation = max(1, int(round(fraction * len(participants))))
    validation_participants = rng.choice(participants, size=n_validation, replace=False)
    is_validation = np.isin(groups, validation_participants)
    return np.flatnonzero(~is_validation), np.flatnonzero(is_validation)


# Preprocessing options, accepted by every prepare_* function (all off by default,
# so tree notebooks keep the raw values and NaNs they were written against):
#   impute=True              replace missing sensor values with the training mean
#   scale=True               standardize each feature with training mean and std
#   missing_indicators=True  with impute, append a 0/1 "was missing" column for each
#                            feature that has missing values in the training split
# Everything is fitted on the training participants only and then applied to the
# test participants. The original 170 columns stay first and in feature_cols order,
# so column positions from feature_cols still select sensor groups; any indicator
# columns come after them, named in model_feature_cols.


def prepare_chain_data(data_dir=DEFAULT_DATA_DIR, **preprocessing):
    """Load shared X arrays, aligned label frames (NaN means unknown), and groups.

    Within each split, row i has the same meaning in X, labels, and groups.
    Each integer group indexes the corresponding participant in that split's paths.
    """
    return _load_phone_data(CHAIN_LABELS, data_dir, **preprocessing)


def prepare_walking_data(data_dir=DEFAULT_DATA_DIR, **preprocessing):
    """Prepare known walking observations using the original notebook split."""
    return _prepare_label_data("label:FIX_walking", "walking", data_dir, **preprocessing)


def prepare_phone_in_pocket_data(data_dir=DEFAULT_DATA_DIR, **preprocessing):
    """Prepare known phone-in-pocket observations on the walking participant split."""
    return _prepare_label_data(
        "label:PHONE_IN_POCKET", "phone_in_pocket", data_dir, **preprocessing
    )


def prepare_outdoors_data(data_dir=DEFAULT_DATA_DIR, **preprocessing):
    """Prepare known outdoor observations on the walking participant split."""
    return _prepare_label_data("label:OR_outside", "outdoors", data_dir, **preprocessing)


def prepare_all_labels_data(data_dir=DEFAULT_DATA_DIR, **preprocessing):
    """Like prepare_chain_data, but with all 51 ExtraSensory labels.

    train_labels / test_labels columns are the label names without "label:"
    (e.g. "FIX_walking"); NaN means the participant did not report that label.
    """
    sample_path = next(Path(data_dir).glob("*.features_labels.csv.gz"))
    columns = pd.read_csv(sample_path, nrows=0).columns
    targets = {
        column.removeprefix("label:"): column
        for column in columns
        if column.startswith("label:")
    }
    return _load_phone_data(targets, data_dir, **preprocessing)


def make_preprocessor(impute=False, scale=False, missing_indicators=False):
    """Return an unfitted imputer/scaler pipeline, or None when both are off.

    Use it directly to refit inside cross-validation folds, so validation
    participants never contribute to the means and standard deviations.
    """
    if missing_indicators and not impute:
        raise ValueError("missing_indicators=True requires impute=True")
    steps = []
    if impute:
        steps.append(SimpleImputer(
            strategy="mean",
            add_indicator=missing_indicators,
            # Keep all-missing columns (filled with 0) so positions never shift.
            keep_empty_features=True,
        ))
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps) if steps else None


def _load_phone_data(
    targets, data_dir, impute=False, scale=False, missing_indicators=False
):
    preprocessor = make_preprocessor(impute, scale, missing_indicators)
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

    result["preprocessor"] = preprocessor
    result["model_feature_cols"] = feature_cols
    if preprocessor is not None:
        result["X_train"] = preprocessor.fit_transform(result["X_train"]).astype(np.float32)
        result["X_test"] = preprocessor.transform(result["X_test"]).astype(np.float32)
        result["model_feature_cols"] = list(preprocessor.get_feature_names_out(feature_cols))
    return result


def _prepare_label_data(target, suffix, data_dir, **preprocessing):
    """Keep the single-label notebook API and filter only its requested target."""
    result = _load_phone_data({suffix: target}, data_dir, **preprocessing)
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
