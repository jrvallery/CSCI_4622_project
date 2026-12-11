# Archived notebook: `neural_net_fresh.ipynb`

Archived from commit `8ca4bce`. Restore the original file (with figures) with:

```sh
git show 8ca4bce:neural_net_fresh.ipynb > neural_net_fresh.ipynb
```

Below: every cell in order. Markdown cells are quoted; code cells are shown as code, followed by their saved text output (truncated to 40 lines; figures and styled tables omitted).

---

> # Neural networks and reduced sensor sets
>
> Comparison of a multilabel neural network using accelerometer, gyroscope, magnetometer, location, and all phone features.

> ## 1. Tools and settings
>
> Training uses the CPU and fixed random seeds.

**Cell 3**

```python
from pathlib import Path
from itertools import combinations
import copy
import hashlib
import json
import platform
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.exceptions import ConvergenceWarning
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
MAX_EPOCHS = 10
PATIENCE = 2
BATCH_SIZE = 1024
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.001
CUTOFFS = np.arange(0.05, 1.0, 0.05)
MIN_THRESHOLD_EXAMPLES = 20
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
device = torch.device("cpu")
output_dir = Path("results/neural_net_fresh")
output_dir.mkdir(parents=True, exist_ok=True)
versions = {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__}
print(versions)
```

Output:

```text
{'python': '3.14.7', 'numpy': '2.5.3', 'pandas': '3.0.5', 'sklearn': '1.9.1', 'torch': '2.15.0+cu132'}
```

> ## 2. Separate participants
>
> Preserve the original 12 test participants and use 36 other participants for training and 12 for validation.

**Cell 5**

```python
data_dir = Path("data/ExtraSensory.per_uuid_features_labels")
paths = sorted(data_dir.glob("*.features_labels.csv.gz"))
assert len(paths) == 60
order = np.random.default_rng(SEED).permutation(len(paths))
test_paths = [paths[i] for i in order[:12]]
validation_paths = [paths[i] for i in order[12:24]]
train_paths = [paths[i] for i in order[24:]]
assert set(train_paths).isdisjoint(validation_paths)
assert set(train_paths).isdisjoint(test_paths)
assert set(validation_paths).isdisjoint(test_paths)
manifest = {"train": [p.name for p in train_paths],
            "validation": [p.name for p in validation_paths],
            "test": [p.name for p in test_paths]}
(output_dir / "participant_split.json").write_text(json.dumps(manifest, indent=2))
print("36 training, 12 validation, 12 test participants; no overlap.")
```

Output:

```text
36 training, 12 validation, 12 test participants; no overlap.
```

> ## 3. Read features and labels
>
> Load training and validation data first, retaining unknown labels as missing rather than turning them into negatives.

**Cell 7**

```python
columns = pd.read_csv(paths[0], nrows=0).columns
feature_cols = [c for c in columns if c not in {"timestamp", "datetime", "label_source"}
                and not c.startswith(("label:", "watch_acceleration:", "watch_heading:"))]
label_cols = [c for c in columns if c.startswith("label:")]
assert len(feature_cols) == 170 and len(label_cols) == 51

def load_people(participant_paths):
    features, labels = [], []
    for path in participant_paths:
        frame = pd.read_csv(path, usecols=feature_cols + label_cols)
        features.append(frame[feature_cols].to_numpy(dtype=np.float32))
        labels.append(frame[label_cols].to_numpy(dtype=np.float32))
    return np.concatenate(features), np.concatenate(labels)

X_train_raw, y_train = load_people(train_paths)
X_validation_raw, y_validation = load_people(validation_paths)
assert np.isin(y_train[np.isfinite(y_train)], [0, 1]).all()
assert np.isin(y_validation[np.isfinite(y_validation)], [0, 1]).all()
positive_counts = (y_train == 1).sum(axis=0)
negative_counts = (y_train == 0).sum(axis=0)
supported = (positive_counts > 0) & (negative_counts > 0)
label_support = pd.DataFrame({"Label": label_cols, "Train positives": positive_counts,
    "Train negatives": negative_counts, "Validation positives": (y_validation == 1).sum(axis=0),
    "Validation negatives": (y_validation == 0).sum(axis=0), "Train supported": supported})
label_support.to_csv(output_dir / "label_support.csv", index=False)
display(label_support)
print("Rows:", len(y_train), "training and", len(y_validation), "validation")
```

Output:

```text
                            Label  Train positives  Train negatives  \
0                label:LYING_DOWN            69330           124106   
1                   label:SITTING            84510           111113   
2               label:FIX_walking            14177           181446   
3               label:FIX_running              419            93348   
4                 label:BICYCLING             2921            73654   
5                  label:SLEEPING            55053           132310   
6                  label:LAB_WORK             1528            21723   
7                  label:IN_CLASS             2647            59809   
8              label:IN_A_MEETING             2979           145060   
9        label:LOC_main_workplace            20763           115514   
10               label:OR_indoors           118585             8988   
11               label:OR_outside             8988            79142   
12                 label:IN_A_CAR             4456           105253   
13                 label:ON_A_BUS             1391           111588   
14   label:DRIVE_-_I_M_THE_DRIVER             5651            92905   
15  label:DRIVE_-_I_M_A_PASSENGER             1951            91370   
16                 label:LOC_home            99147           138564   
17           label:FIX_restaurant             1067            81934   
18          label:PHONE_IN_POCKET            14847            69488   
19              label:OR_exercise             4689           154106   
20                  label:COOKING             2628           136966   
21                 label:SHOPPING             1603           108545   
22                label:STROLLING              697            24245   
23       label:DRINKING__ALCOHOL_             1180            51026   
24         label:BATHING_-_SHOWER             1506           146236   
25                 label:CLEANING             1846           105519   
26            label:DOING_LAUNDRY              367            52994   
27           label:WASHING_DISHES              685            87729   
28              label:WATCHING_TV            10275           121128   
29     label:SURFING_THE_INTERNET             9549           103708   
30               label:AT_A_PARTY              763            40572   
31                 label:AT_A_BAR              339            19572   
32                label:LOC_beach              233            31133   
33                  label:SINGING              167             6831   
34                  label:TALKING            23600           163257   
35            label:COMPUTER_WORK            26120           149447   
36                   label:EATING            11459           185493   
37                   label:TOILET             1783           147551   
38                 label:GROOMING             2516           132429   
... (66 more lines)
```

> ## 4. Prepare numeric inputs
>
> Fit median imputation and standardization on training data only, then clip standardized inputs to between -10 and 10 to limit extreme values.

**Cell 9**

```python
imputer = SimpleImputer(strategy="median", keep_empty_features=True)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train_raw))
X_validation_scaled = scaler.transform(imputer.transform(X_validation_raw))
print("Fraction of validation values clipped:", np.mean(np.abs(X_validation_scaled) > 10))
X_train = np.clip(X_train_scaled, -10, 10).astype(np.float32)
X_validation = np.clip(X_validation_scaled, -10, 10).astype(np.float32)
assert np.isfinite(X_train).all() and np.isfinite(X_validation).all()
joblib.dump({"imputer": imputer, "scaler": scaler, "clip": 10,
             "feature_cols": feature_cols, "label_cols": label_cols}, output_dir / "preprocessing.joblib")
del X_train_raw, X_validation_raw, X_train_scaled, X_validation_scaled
```

Output:

```text
Fraction of validation values clipped: 0.002180588418852689
```

> ## 5. Define the sensor sets
>
> Compare every nonempty combination of four sensor groups against all phone features, which also include audio, phone state, and other readings.

**Cell 11**

```python
group_prefixes = {"Accelerometer": ("raw_acc:",), "Gyroscope": ("proc_gyro:",),
                  "Magnetometer": ("raw_magnet:",),
                  "Location": ("location:", "location_quick_features:")}
sensor_sets = {}
for size in range(1, 5):
    for names in combinations(group_prefixes, size):
        prefixes = tuple(prefix for name in names for prefix in group_prefixes[name])
        sensor_sets[" + ".join(names)] = [i for i, column in enumerate(feature_cols)
                                               if column.startswith(prefixes)]
sensor_sets["All phone features"] = list(range(len(feature_cols)))
assert len(sensor_sets) == 16
assert [len(sensor_sets[name]) for name in group_prefixes] == [26, 26, 31, 17]
sensor_info = pd.DataFrame([{"Sensor set": name, "Features": len(indices)}
                           for name, indices in sensor_sets.items()])
display(sensor_info)
```

Output:

```text
                                           Sensor set  Features
0                                       Accelerometer        26
1                                           Gyroscope        26
2                                        Magnetometer        31
3                                            Location        17
4                           Accelerometer + Gyroscope        52
5                        Accelerometer + Magnetometer        57
6                            Accelerometer + Location        43
7                            Gyroscope + Magnetometer        57
8                                Gyroscope + Location        43
9                             Magnetometer + Location        48
10           Accelerometer + Gyroscope + Magnetometer        83
11               Accelerometer + Gyroscope + Location        69
12            Accelerometer + Magnetometer + Location        74
13                Gyroscope + Magnetometer + Location        74
14  Accelerometer + Gyroscope + Magnetometer + Loc...       100
15                                 All phone features       170
```

> ## 6. Score labels and choose validation cutoffs
>
> Choose each label cutoff by validation balanced accuracy when at least 20 positives and 20 negatives are known, otherwise retain 0.5.

**Cell 13**

```python
def score_labels(y, scores, cutoffs):
    known = np.isfinite(y)
    actual_positive = y == 1
    predicted_positive = scores > np.asarray(cutoffs)
    tp = (known & actual_positive & predicted_positive).sum(axis=0)
    fp = (known & ~actual_positive & predicted_positive).sum(axis=0)
    fn = (known & actual_positive & ~predicted_positive).sum(axis=0)
    tn = (known & ~actual_positive & ~predicted_positive).sum(axis=0)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(label_cols)), where=tp + fp > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(label_cols)), where=tp + fn > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros(len(label_cols)), where=tn + fp > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(label_cols)), where=2 * tp + fp + fn > 0)
    eligible = supported & (tp + fn > 0) & (tn + fp > 0)
    result = pd.DataFrame({"Label": label_cols, "Known": known.sum(axis=0), "Positives": tp + fn,
        "Evaluable": eligible, "Precision": precision, "Recall": recall,
        "F1": f1, "Balanced accuracy": (recall + specificity) / 2})
    result.loc[~eligible, ["Precision", "Recall", "F1", "Balanced accuracy"]] = np.nan
    return result

def choose_cutoffs(y, scores):
    cutoffs = np.full(len(label_cols), 0.5)
    enough = supported & ((y == 1).sum(axis=0) >= MIN_THRESHOLD_EXAMPLES) & ((y == 0).sum(axis=0) >= MIN_THRESHOLD_EXAMPLES)
    # Try cutoffs closest to 0.5 first, keeping them if scores tie.
    candidates = sorted(CUTOFFS, key=lambda value: (abs(value - 0.5), value))
    best = np.full(len(label_cols), -np.inf)
    for cutoff in candidates:
        values = score_labels(y, scores, cutoff)["Balanced accuracy"].to_numpy()
        better = enough & (values > best + 1e-12)
        cutoffs[better] = cutoff
        best[better] = values[better]
    return cutoffs

def macro_scores(table):
    result = table[["Precision", "Recall", "F1", "Balanced accuracy"]].mean().to_dict()
    result["Evaluable labels"] = int(table["Evaluable"].sum())
    return result
```

> ## 7. Define and train a small network
>
> Use shared hidden layers and a masked loss so missing answers never contribute to training or validation loss.

**Cell 15**

```python
def build_model(input_count, hidden):
    layers = []
    previous = input_count
    for width in hidden:
        layers.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(0.3)])
        previous = width
    layers.append(nn.Linear(previous, len(label_cols)))
    return nn.Sequential(*layers).to(device)

def make_loader(X, y, shuffle):
    known = np.isfinite(y) & supported[None, :]
    keep = known.any(axis=1)
    dataset = TensorDataset(torch.from_numpy(X[keep]),
        torch.from_numpy(np.nan_to_num(y[keep], nan=0.0).astype(np.float32)),
        torch.from_numpy(known[keep].astype(np.float32)))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))

def predict_scores(model, X):
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(X), 2048):
            batches.append(torch.sigmoid(model(torch.from_numpy(X[start:start + 2048]).to(device))).cpu().numpy())
    return np.concatenate(batches)

def train_network(X, y, X_val, y_val, hidden, weighting, run_name):
    torch.manual_seed(SEED)
    model = build_model(X.shape[1], hidden)
    ratio = np.divide(negative_counts, positive_counts,
                      out=np.ones(len(label_cols), dtype=np.float32), where=positive_counts > 0)
    weights = np.sqrt(ratio) if weighting == "sqrt" else ratio
    weights = np.clip(weights, 0.05, 20).astype(np.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, device=device), reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    training = make_loader(X, y, True)
    validation = make_loader(X_val, y_val, False)
    best_loss, wait, best_epoch = float("inf"), 0, 0
    best_state, history = None, []
    for epoch in range(MAX_EPOCHS):
        model.train()
        train_sums = np.zeros(len(label_cols))
        train_counts = np.zeros(len(label_cols))
        for features, answers, known in training:
            features, answers, known = features.to(device), answers.to(device), known.to(device)
            optimizer.zero_grad()
            losses = loss_function(model(features), answers)
            counts = known.sum(dim=0)
            per_label_loss = (losses * known).sum(dim=0) / counts.clamp(min=1)
            loss = per_label_loss[counts > 0].mean()
            loss.backward()
            optimizer.step()
            train_sums += (losses.detach() * known).sum(dim=0).cpu().numpy()
            train_counts += counts.cpu().numpy()
        model.eval()
        val_sums, val_counts = np.zeros(len(label_cols)), np.zeros(len(label_cols))
        with torch.no_grad():
            for features, answers, known in validation:
                features, answers, known = features.to(device), answers.to(device), known.to(device)
                losses = loss_function(model(features), answers)
                val_sums += (losses * known).sum(dim=0).cpu().numpy()
                val_counts += known.sum(dim=0).cpu().numpy()
        train_loss = np.mean(train_sums[train_counts > 0] / train_counts[train_counts > 0])
        val_loss = np.mean(val_sums[val_counts > 0] / val_counts[val_counts > 0])
        assert np.isfinite(val_loss)
        history.append({"Epoch": epoch + 1, "Training loss": train_loss, "Validation loss": val_loss})
        print(f"{run_name}: epoch {epoch + 1}, train {train_loss:.4f}, validation {val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, wait, best_epoch = val_loss, 0, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch
```

> ## 8. Fit a logistic-regression baseline
>
> Train one class-balanced logistic classifier per known label using stochastic gradient descent, with the same input preparation and validation cutoff procedure.

**Cell 17**

```python
logistic_models = []
logistic_validation = np.zeros_like(y_validation, dtype=np.float32)
logistic_warnings = []
start_time = time.perf_counter()
for index, label in enumerate(label_cols):
    if not supported[index]:
        logistic_models.append(None)
        continue
    known = np.isfinite(y_train[:, index])
    classifier = SGDClassifier(loss="log_loss", penalty="l2", alpha=0.0001,
                               class_weight="balanced", max_iter=100, tol=0.001,
                               average=True, random_state=SEED)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_train[known], y_train[known, index].astype(int))
    logistic_warnings.extend([{"Label": label, "Warning": str(w.message)} for w in caught])
    logistic_models.append(classifier)
    logistic_validation[:, index] = classifier.predict_proba(X_validation)[:, list(classifier.classes_).index(1)]
    print("Finished logistic label:", label, flush=True)
logistic_cutoffs = choose_cutoffs(y_validation, logistic_validation)
logistic_validation_results = score_labels(y_validation, logistic_validation, logistic_cutoffs)
logistic_validation_results.to_csv(output_dir / "logistic_validation_labels.csv", index=False)
joblib.dump(logistic_models, output_dir / "logistic_models.joblib")
(output_dir / "logistic_warnings.json").write_text(json.dumps(logistic_warnings, indent=2))
print("Logistic seconds:", time.perf_counter() - start_time)
print("Convergence warnings:", len(logistic_warnings))
display(pd.DataFrame([macro_scores(logistic_validation_results)], index=["Logistic regression"]))
```

Output:

```text
Finished logistic label: label:LYING_DOWN

Finished logistic label: label:SITTING

Finished logistic label: label:FIX_walking

Finished logistic label: label:FIX_running

Finished logistic label: label:BICYCLING

Finished logistic label: label:SLEEPING

Finished logistic label: label:LAB_WORK

Finished logistic label: label:IN_CLASS

Finished logistic label: label:IN_A_MEETING

Finished logistic label: label:LOC_main_workplace

Finished logistic label: label:OR_indoors

Finished logistic label: label:OR_outside

Finished logistic label: label:IN_A_CAR

Finished logistic label: label:ON_A_BUS

Finished logistic label: label:DRIVE_-_I_M_THE_DRIVER

Finished logistic label: label:DRIVE_-_I_M_A_PASSENGER

Finished logistic label: label:LOC_home

Finished logistic label: label:FIX_restaurant

Finished logistic label: label:PHONE_IN_POCKET

Finished logistic label: label:OR_exercise

... (70 more lines)
```

> ## 9. Compare four small network configurations
>
> Choose the all-phone network by macro validation balanced accuracy after applying the same cutoff-selection procedure to each candidate.

**Cell 19**

```python
configurations = [
    {"name": "64 units, sqrt weights", "hidden": [64], "weighting": "sqrt"},
    {"name": "64 units, capped full weights", "hidden": [64], "weighting": "full"},
    {"name": "128 and 64 units, sqrt weights", "hidden": [128, 64], "weighting": "sqrt"},
    {"name": "128 and 64 units, capped full weights", "hidden": [128, 64], "weighting": "full"},
]
candidate_models, candidate_cutoffs, candidate_rows = {}, {}, []
candidate_histories = {}
for config in configurations:
    start_time = time.perf_counter()
    model, history, best_epoch = train_network(X_train, y_train, X_validation, y_validation,
        config["hidden"], config["weighting"], config["name"])
    scores = predict_scores(model, X_validation)
    cutoffs = choose_cutoffs(y_validation, scores)
    table = score_labels(y_validation, scores, cutoffs)
    candidate_models[config["name"]] = model
    candidate_cutoffs[config["name"]] = cutoffs
    candidate_histories[config["name"]] = history
    candidate_rows.append({"Configuration": config["name"], "Best epoch": best_epoch,
                           "Seconds": time.perf_counter() - start_time, **macro_scores(table)})
    table.to_csv(output_dir / f"candidate_{len(candidate_rows)}_validation_labels.csv", index=False)
    history.to_csv(output_dir / f"candidate_{len(candidate_rows)}_history.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(output_dir / "network_candidates.csv", index=False)
    print("Finished configuration:", config["name"], macro_scores(table), flush=True)
network_candidates = pd.DataFrame(candidate_rows).set_index("Configuration")
best_name = network_candidates["Balanced accuracy"].idxmax()
best_config = next(config for config in configurations if config["name"] == best_name)
display(network_candidates)
print("Selected:", best_name)
```

Output:

```text
64 units, sqrt weights: epoch 1, train 0.4886, validation 0.4662

64 units, sqrt weights: epoch 2, train 0.3604, validation 0.4502

64 units, sqrt weights: epoch 3, train 0.3348, validation 0.4463

64 units, sqrt weights: epoch 4, train 0.3224, validation 0.4456

64 units, sqrt weights: epoch 5, train 0.3153, validation 0.4478

64 units, sqrt weights: epoch 6, train 0.3106, validation 0.4461

Finished configuration: 64 units, sqrt weights {'Precision': 0.21314116607453787, 'Recall': 0.7546630902087799, 'F1': 0.2758500769907034, 'Balanced accuracy': 0.7388959692468614, 'Evaluable labels': 49}

64 units, capped full weights: epoch 1, train 0.7468, validation 0.7766

64 units, capped full weights: epoch 2, train 0.5749, validation 0.7653

64 units, capped full weights: epoch 3, train 0.5351, validation 0.7648

64 units, capped full weights: epoch 4, train 0.5157, validation 0.7645

64 units, capped full weights: epoch 5, train 0.5038, validation 0.7713

64 units, capped full weights: epoch 6, train 0.4959, validation 0.7730

Finished configuration: 64 units, capped full weights {'Precision': 0.2123244072424465, 'Recall': 0.7673909400618143, 'F1': 0.27761178318831703, 'Balanced accuracy': 0.744138917694141, 'Evaluable labels': 49}

128 and 64 units, sqrt weights: epoch 1, train 0.4694, validation 0.4517

128 and 64 units, sqrt weights: epoch 2, train 0.3529, validation 0.4464

128 and 64 units, sqrt weights: epoch 3, train 0.3326, validation 0.4454

128 and 64 units, sqrt weights: epoch 4, train 0.3236, validation 0.4478

128 and 64 units, sqrt weights: epoch 5, train 0.3177, validation 0.4483

Finished configuration: 128 and 64 units, sqrt weights {'Precision': 0.212190058851737, 'Recall': 0.7478958062672278, 'F1': 0.2755466387613271, 'Balanced accuracy': 0.7397650360063777, 'Evaluable labels': 49}

... (29 more lines)
```

> ## 10. Compare all sensor combinations
>
> Keep the selected network settings fixed across sensor sets and choose each set’s cutoffs only from validation data.

**Cell 21**

```python
sensor_models, sensor_cutoffs, sensor_rows = {}, {}, []
sensor_histories = {}
for number, (name, indices) in enumerate(sensor_sets.items(), start=1):
    start_time = time.perf_counter()
    if name == "All phone features":
        model = candidate_models[best_name]
        history = candidate_histories[best_name]
        best_epoch = int(network_candidates.loc[best_name, "Best epoch"])
        cutoffs = candidate_cutoffs[best_name]
    else:
        model, history, best_epoch = train_network(
            X_train[:, indices], y_train, X_validation[:, indices], y_validation,
            best_config["hidden"], best_config["weighting"], name)
        cutoffs = choose_cutoffs(y_validation, predict_scores(model, X_validation[:, indices]))
    table = score_labels(y_validation, predict_scores(model, X_validation[:, indices]), cutoffs)
    sensor_models[name], sensor_cutoffs[name], sensor_histories[name] = model, cutoffs, history
    sensor_rows.append({"Sensor set": name, "Features": len(indices), "Best epoch": best_epoch,
                       "Seconds": time.perf_counter() - start_time, **macro_scores(table)})
    table.to_csv(output_dir / f"sensor_{number:02d}_validation_labels.csv", index=False)
    history.to_csv(output_dir / f"sensor_{number:02d}_history.csv", index=False)
    torch.save(model.state_dict(), output_dir / f"sensor_{number:02d}.pt")
    pd.DataFrame(sensor_rows).to_csv(output_dir / "sensor_validation.csv", index=False)
    print("Finished sensor set:", name, macro_scores(table), flush=True)
sensor_validation = pd.DataFrame(sensor_rows).set_index("Sensor set")
display(sensor_validation)
```

Output:

```text
Accelerometer: epoch 1, train 0.8807, validation 0.8763

Accelerometer: epoch 2, train 0.7865, validation 0.8766

Accelerometer: epoch 3, train 0.7671, validation 0.8805

Finished sensor set: Accelerometer {'Precision': 0.16412510973171163, 'Recall': 0.6741706518471408, 'F1': 0.21547472772341594, 'Balanced accuracy': 0.6548542632557652, 'Evaluable labels': 49}

Gyroscope: epoch 1, train 0.8882, validation 0.8757

Gyroscope: epoch 2, train 0.8099, validation 0.8659

Gyroscope: epoch 3, train 0.7980, validation 0.8638

Gyroscope: epoch 4, train 0.7920, validation 0.8623

Gyroscope: epoch 5, train 0.7882, validation 0.8642

Gyroscope: epoch 6, train 0.7848, validation 0.8615

Gyroscope: epoch 7, train 0.7831, validation 0.8625

Gyroscope: epoch 8, train 0.7817, validation 0.8619

Finished sensor set: Gyroscope {'Precision': 0.16419669420988603, 'Recall': 0.6544942477616777, 'F1': 0.21860405763945404, 'Balanced accuracy': 0.6583946428190002, 'Evaluable labels': 49}

Magnetometer: epoch 1, train 0.9210, validation 0.9412

Magnetometer: epoch 2, train 0.8428, validation 0.9337

Magnetometer: epoch 3, train 0.8220, validation 0.9357

Magnetometer: epoch 4, train 0.8114, validation 0.9379

Finished sensor set: Magnetometer {'Precision': 0.1531798704025903, 'Recall': 0.6408726783797583, 'F1': 0.19839270434198633, 'Balanced accuracy': 0.6069165816412846, 'Evaluable labels': 49}

Location: epoch 1, train 0.8938, validation 0.8869

Location: epoch 2, train 0.8025, validation 0.8978

... (190 more lines)
```

> ## 11. Freeze choices before testing
>
> Select the smallest tested sensor set within five percentage points of the all-phone validation balanced accuracy, without consulting test results.

**Cell 23**

```python
all_phone_ba = sensor_validation.loc["All phone features", "Balanced accuracy"]
selection = sensor_validation.drop(index="All phone features").copy()
selection["Sensor groups"] = [name.count(" + ") + 1 for name in selection.index]
selection["Validation BA difference (points)"] = 100 * (selection["Balanced accuracy"] - all_phone_ba)
within_target = selection[selection["Balanced accuracy"] >= all_phone_ba - 0.05]
if len(within_target):
    selected_sensor_set = within_target.sort_values(
        ["Sensor groups", "Features", "Balanced accuracy"], ascending=[True, True, False]).index[0]
else:
    selected_sensor_set = "All phone features"
run_settings = {"versions": versions, "seed": SEED, "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY, "dropout": 0.3, "clip_standardized_inputs": 10,
    "loss": "mean per-label masked BCE, positive weights clipped to [0.05, 20]",
    "threshold_objective": "validation balanced accuracy", "threshold_grid": CUTOFFS.tolist(),
    "minimum_positive_and_negative_threshold_examples": MIN_THRESHOLD_EXAMPLES,
    "best_config": best_config, "selected_sensor_set": selected_sensor_set,
    "feature_cols": feature_cols, "label_cols": label_cols, "supported_labels": supported.tolist(),
    "sensor_sets": sensor_sets, "sensor_cutoffs": {k: v.tolist() for k, v in sensor_cutoffs.items()},
    "logistic_cutoffs": logistic_cutoffs.tolist(),
    "test_limitation": "These participants were examined in earlier project work; no tuning on this run's test scores."}
(output_dir / "frozen_settings.json").write_text(json.dumps(run_settings, indent=2))
print("Frozen network:", best_name)
print("Selected reduced sensor set:", selected_sensor_set)
print("Five-point target uses mean balanced accuracy, not every individual label.")
```

Output:

```text
Frozen network: 64 units, capped full weights
Selected reduced sensor set: All phone features
Five-point target uses mean balanced accuracy, not every individual label.
```

> ## 12. Evaluate the fixed models on test participants
>
> Apply every frozen model and cutoff once to the original test participants and report the selected set without changing it afterward.

**Cell 25**

```python
X_test_raw, y_test = load_people(test_paths)
X_test = np.clip(scaler.transform(imputer.transform(X_test_raw)), -10, 10).astype(np.float32)
assert np.isfinite(X_test).all()
del X_test_raw
test_rows, test_label_results = [], {}
for number, (name, indices) in enumerate(sensor_sets.items(), start=1):
    scores = predict_scores(sensor_models[name], X_test[:, indices])
    table = score_labels(y_test, scores, sensor_cutoffs[name])
    test_label_results[name] = table
    test_rows.append({"Sensor set": name, "Features": len(indices), **macro_scores(table)})
    table.to_csv(output_dir / f"sensor_{number:02d}_test_labels.csv", index=False)
sensor_test = pd.DataFrame(test_rows).set_index("Sensor set")
sensor_test["BA difference from all phone (points)"] = 100 * (
    sensor_test["Balanced accuracy"] - sensor_test.loc["All phone features", "Balanced accuracy"])
sensor_test.to_csv(output_dir / "sensor_test.csv")
logistic_test_scores = np.zeros_like(y_test, dtype=np.float32)
for index, classifier in enumerate(logistic_models):
    if classifier is not None:
        logistic_test_scores[:, index] = classifier.predict_proba(X_test)[:, list(classifier.classes_).index(1)]
logistic_test_results = score_labels(y_test, logistic_test_scores, logistic_cutoffs)
logistic_test_results.to_csv(output_dir / "logistic_test_labels.csv", index=False)
model_comparison = pd.DataFrame([
    {"Model": "Logistic regression, all phone", **macro_scores(logistic_test_results)},
    {"Model": "Neural network, all phone", **macro_scores(test_label_results["All phone features"])},
    {"Model": "Neural network, validation-selected sensors", **macro_scores(test_label_results[selected_sensor_set])},
]).set_index("Model")
model_comparison.to_csv(output_dir / "model_test_comparison.csv")
display(sensor_test)
display(model_comparison)
```

Output:

```text
                                                    Features  Precision  \
Sensor set                                                                
Accelerometer                                             26   0.158374   
Gyroscope                                                 26   0.158759   
Magnetometer                                              31   0.129085   
Location                                                  17   0.155965   
Accelerometer + Gyroscope                                 52   0.166100   
Accelerometer + Magnetometer                              57   0.147066   
Accelerometer + Location                                  43   0.191465   
Gyroscope + Magnetometer                                  57   0.146229   
Gyroscope + Location                                      43   0.188929   
Magnetometer + Location                                   48   0.163571   
Accelerometer + Gyroscope + Magnetometer                  83   0.153110   
Accelerometer + Gyroscope + Location                      69   0.185344   
Accelerometer + Magnetometer + Location                   74   0.176414   
Gyroscope + Magnetometer + Location                       74   0.172985   
Accelerometer + Gyroscope + Magnetometer + Loca...       100   0.186007   
All phone features                                       170   0.209113   

                                                      Recall        F1  \
Sensor set                                                               
Accelerometer                                       0.609145  0.198109   
Gyroscope                                           0.604767  0.210254   
Magnetometer                                        0.548795  0.162758   
Location                                            0.659263  0.185304   
Accelerometer + Gyroscope                           0.659221  0.205735   
Accelerometer + Magnetometer                        0.592633  0.185993   
Accelerometer + Location                            0.613961  0.225316   
Gyroscope + Magnetometer                            0.626858  0.190210   
Gyroscope + Location                                0.642136  0.241810   
Magnetometer + Location                             0.646600  0.204264   
Accelerometer + Gyroscope + Magnetometer            0.671956  0.197707   
Accelerometer + Gyroscope + Location                0.653721  0.233624   
Accelerometer + Magnetometer + Location             0.611440  0.219767   
Gyroscope + Magnetometer + Location                 0.626793  0.216120   
Accelerometer + Gyroscope + Magnetometer + Loca...  0.650661  0.229769   
All phone features                                  0.740752  0.273601   

                                                    Balanced accuracy  \
Sensor set                                                              
... (71 more lines)
```

> ## 13. Plot the comparisons
>
> Plot macro test balanced accuracy, F1, and the selected network learning curve.

**Cell 27**

```python
plt.rcParams.update({"font.size": 10, "savefig.dpi": 300})
plot_table = sensor_test.iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
for ax, metric in zip(axes, ["Balanced accuracy", "F1"]):
    colors = ["#d97706" if name == selected_sensor_set else "#2563eb" for name in plot_table.index]
    ax.barh(plot_table.index, plot_table[metric] * 100, color=colors)
    ax.set_xlabel(f"Macro test {metric.lower()} (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
axes[0].axvline(50, color="gray", linestyle="--", linewidth=1)
fig.suptitle("Fixed neural network sensor comparison\nOrange: sensor set selected using validation data")
fig.tight_layout()
fig.savefig(output_dir / "sensor_test_comparison.png", bbox_inches="tight")
fig.savefig(output_dir / "sensor_test_comparison.pdf", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(8, 4))
candidate_histories[best_name].plot(x="Epoch", y=["Training loss", "Validation loss"], ax=ax)
ax.set_ylabel("Mean per-label weighted loss")
ax.set_title("Selected all-phone network learning curve")
fig.tight_layout()
fig.savefig(output_dir / "learning_curve.png", bbox_inches="tight")
plt.show()
```

Output:

```text
[figure]
[figure]
```

> ## 14. Compare label-level results
>
> Compare per-label scores and support counts for all phone features and the validation-selected sensor set.

**Cell 29**

```python
label_comparison = test_label_results["All phone features"][["Label", "Known", "Positives", "Evaluable", "F1", "Balanced accuracy"]].copy()
label_comparison = label_comparison.rename(columns={"F1": "All phone F1", "Balanced accuracy": "All phone BA"})
label_comparison["Selected sensors F1"] = test_label_results[selected_sensor_set]["F1"]
label_comparison["Selected sensors BA"] = test_label_results[selected_sensor_set]["Balanced accuracy"]
label_comparison["BA difference (points)"] = 100 * (label_comparison["Selected sensors BA"] - label_comparison["All phone BA"])
label_comparison.to_csv(output_dir / "label_test_comparison.csv", index=False)
display(label_comparison.sort_values("All phone F1", ascending=False))
print("Selected sensor set:", selected_sensor_set)
print("Selected-set test BA difference:", sensor_test.loc[selected_sensor_set, "BA difference from all phone (points)"])
print("All decisions were fixed before this test evaluation.")
```

Output:

```text
                            Label  Known  Positives  Evaluable  All phone F1  \
10               label:OR_indoors  38281      36910       True      0.919621   
48           label:PHONE_ON_TABLE  30543      23189       True      0.893681   
5                  label:SLEEPING  59647      17479       True      0.821418   
0                label:LYING_DOWN  61485      20440       True      0.820596   
16                 label:LOC_home  67365      32096       True      0.792284   
1                   label:SITTING  61485      24993       True      0.751601   
9        label:LOC_main_workplace  38603       7609       True      0.660228   
18          label:PHONE_IN_POCKET  26337       5305       True      0.590204   
35            label:COMPUTER_WORK  41632       6782       True      0.525099   
6                  label:LAB_WORK  18043       1795       True      0.447157   
45                label:AT_SCHOOL  51324       5012       True      0.387596   
7                  label:IN_CLASS  14590       1432       True      0.385347   
44              label:OR_standing  61485      10143       True      0.369325   
30               label:AT_A_PARTY  13228        707       True      0.362134   
11               label:OR_outside  38281       1371       True      0.328003   
2               label:FIX_walking  61485       3703       True      0.326187   
46            label:PHONE_IN_HAND  18473       1789       True      0.306777   
14   label:DRIVE_-_I_M_THE_DRIVER  42649       1628       True      0.303643   
23       label:DRINKING__ALCOHOL_  12836        274       True      0.302491   
12                 label:IN_A_CAR  35282       1095       True      0.292516   
31                 label:AT_A_BAR  13309        212       True      0.263764   
4                 label:BICYCLING  43495       1869       True      0.256257   
19              label:OR_exercise  53660       2828       True      0.248726   
49          label:WITH_CO-WORKERS  15699       1236       True      0.246766   
28              label:WATCHING_TV  37058       1332       True      0.222244   
29     label:SURFING_THE_INTERNET  35834       4673       True      0.221960   
34                  label:TALKING  46709       4099       True      0.197540   
50             label:WITH_FRIENDS  21455       1461       True      0.185366   
36                   label:EATING  53549       2638       True      0.151023   
40               label:AT_THE_GYM  20412        583       True      0.139440   
37                   label:TOILET  46338        473       True      0.129560   
32                label:LOC_beach  11189        101       True      0.110092   
47             label:PHONE_IN_BAG  12928        260       True      0.101026   
8              label:IN_A_MEETING  37668        934       True      0.094975   
20                  label:COOKING  45412        814       True      0.093835   
25                 label:CLEANING  27166        623       True      0.076603   
21                 label:SHOPPING  14146        142       True      0.074935   
13                 label:ON_A_BUS  33921        267       True      0.068864   
15  label:DRIVE_-_I_M_A_PASSENGER  26192        181       True      0.066438   
... (121 more lines)
```
