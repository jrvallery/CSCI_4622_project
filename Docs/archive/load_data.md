# Archived notebook: `load_data.ipynb`

Archived from commit `8ca4bce`. Restore the original file (with figures) with:

```sh
git show 8ca4bce:load_data.ipynb > load_data.ipynb
```

Below: every cell in order. Markdown cells are quoted; code cells are shown as code, followed by their saved text output (truncated to 40 lines; figures and styled tables omitted).

---

> # SensorScope
>
> Train and evaluate a walking classifier on ExtraSensory phone features.

> ## Data loading
>
> Read one participant file to inspect the dataset columns.

**Cell 3**

```python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sklearn.tree
import sklearn.ensemble
import sklearn.metrics


from matplotlib.ticker import PercentFormatter


def plot_walking_confusion_matrix(conf, title):
    row_totals = conf.sum(axis=1, keepdims=True)
    rates = np.divide(conf, row_totals, out=np.zeros_like(conf, dtype=float), where=row_totals != 0)
    disp = sklearn.metrics.ConfusionMatrixDisplay(rates, display_labels=["Not walking", "Walking"])
    disp.plot(values_format=".1%", im_kw={"vmin": 0, "vmax": 1})
    for (row, col), count in np.ndenumerate(conf):
        disp.text_[row, col].set_text(f"{count:,}\n({rates[row, col]:.1%})")

    colorbar = disp.im_.colorbar
    colorbar.set_label("Share of true-label row")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    disp.ax_.set_title(title)
    disp.figure_.tight_layout()
```

**Cell 4**

```python
data_dir = Path("data/ExtraSensory.per_uuid_features_labels")
path = next(data_dir.glob("*.csv.gz"))

df = pd.read_csv(path)
participant_id = path.name.split(".")[0]

print("Participant:", participant_id)
print("Shape:", df.shape)
```

Output:

```text
Participant: A7599A50-24AE-46A6-8EA6-2576F1011D81
Shape: (3898, 278)
```

> ## Data manipulation
>
> Identify phone features and activity labels, then inspect the label counts for the sample participant.

**Cell 6**

```python
df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)

feature_cols = [
    column
    for column in df.columns
    if column not in {"timestamp", "datetime", "label_source"}
    and not column.startswith("label:")
    and not column.startswith(("watch_acceleration:", "watch_heading:"))
]

label_cols = [
    column for column in df.columns
    if column.startswith("label:")
]
```

Output:

```text
/var/folders/hy/hxwg16y1155cv84zdhsj9grc0000gn/T/ipykernel_15508/3242726061.py:1: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
```

**Cell 7**

```python
print("Features:", len(feature_cols))
print("Labels:", len(label_cols))
print(df[["datetime", *label_cols[:5]]].head())

label_counts = df[label_cols].eq(1).sum().sort_values(ascending=False)

label_counts.head(15).sort_values().plot.barh()
plt.title(f"Most common labels for {participant_id}")
plt.xlabel("Positive observations")
plt.tight_layout()
plt.show()
```

Output:

```text
Features: 170
Labels: 51
                   datetime  label:LYING_DOWN  label:SITTING  \
0 2015-11-05 22:24:57+00:00               0.0            1.0   
1 2015-11-05 22:25:57+00:00               0.0            1.0   
2 2015-11-05 22:26:57+00:00               0.0            1.0   
3 2015-11-05 22:28:07+00:00               0.0            1.0   
4 2015-11-05 22:29:08+00:00               0.0            1.0   

   label:FIX_walking  label:FIX_running  label:BICYCLING  
0                0.0                NaN              NaN  
1                0.0                NaN              NaN  
2                0.0                NaN              NaN  
3                0.0                NaN              NaN  
4                0.0                NaN              NaN  

[figure]
```

> ### Train/test split
>
> Hold out 20% of participants for testing. Each participant contributes rows to a single split.

**Cell 9**

```python
# Hold out entire participants so their observations cannot leak into training.
participant_paths = sorted(data_dir.glob("*.features_labels.csv.gz"))
if len(participant_paths) < 2:
    raise ValueError("At least two participant files are needed for a train/test split.")

test_fraction = 0.2
rng = np.random.default_rng(42)
shuffled_indices = rng.permutation(len(participant_paths))
n_test = min(len(participant_paths) - 1, int(np.ceil(test_fraction * len(participant_paths))))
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


# Missing feature and label values are preserved as NaN.
X_train, y_train = load_split(train_paths)
X_test, y_test = load_split(test_paths)

print(f"Train ({len(train_paths)} participants): {X_train.shape=}, {y_train.shape=}")
print(f"Test ({len(test_paths)} participants): {X_test.shape=}, {y_test.shape=}")
```

Output:

```text
Train (48 participants): X_train.shape=(305008, 170), y_train.shape=(305008, 51)
Test (12 participants): X_test.shape=(72338, 170), y_test.shape=(72338, 51)
```

> ### Filter missing walking labels
>
> For the walking classifier, select the `FIX_walking` column. A `NaN` in that column means walking status is unknown. Apply the same mask to the walking labels and feature rows within each split. Rows with known walking labels are usable even if other activity labels are missing.

**Cell 11**

```python
walking_col = label_cols.index("label:FIX_walking")
walk_train = y_train[:, walking_col]
walk_test = y_test[:, walking_col]

known_train = ~np.isnan(walk_train)
known_test = ~np.isnan(walk_test)

X_train_walking = X_train[known_train]
y_train_walking = walk_train[known_train].astype(np.int8)
X_test_walking = X_test[known_test]
y_test_walking = walk_test[known_test].astype(np.int8)

print(f"Known walking labels in training: {len(y_train_walking):,} of {len(walk_train):,}")
print(f"Known walking labels in testing: {len(y_test_walking):,} of {len(walk_test):,}")
```

Output:

```text
Known walking labels in training: 245,109 of 305,008
Known walking labels in testing: 61,485 of 72,338
```

> ## Model training and evaluation (BINARY DECISION TREE)
>
> Train one decision tree with all phone features and evaluate it on held-out observations with known walking labels.

**Cell 13**

```python
crit = "entropy"
depth = None
model = sklearn.tree.DecisionTreeClassifier(criterion = crit, max_depth = depth, min_samples_split = 2)
model.fit(X_train_walking, y_train_walking)

y_pred = model.predict(X_test_walking)
conf = sklearn.metrics.confusion_matrix(y_test_walking, y_pred, labels=[0, 1])
plot_walking_confusion_matrix(conf, "Walking decision tree on held-out participants")
plt.show()
```

Output:

```text
[figure]
```

> ## Model training and evaluation (RANDOM FOREST N = 100)
>
> Train a random forest with all phone features and evaluate it on held-out observations with known walking labels.

**Cell 15**

```python
count = 100
depth = None
seed = None
model = sklearn.ensemble.RandomForestClassifier(n_estimators=count, max_depth=depth, random_state=seed)
model.fit(X_train_walking, y_train_walking)

y_pred = model.predict(X_test_walking)
conf = sklearn.metrics.confusion_matrix(y_test_walking, y_pred, labels=[0, 1])
plot_walking_confusion_matrix(conf, f"Walking random forest on held-out participants ({count} trees)")
plt.show()
```

Output:

```text
[figure]
```

**Cell 16**

```python
# Tune the walking threshold after running the random forest cell above.
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_predict

# Rebuild participant IDs in the same row order as load_split.
walking_label = label_cols[walking_col]
participant_sizes = [
    len(pd.read_csv(path, usecols=[walking_label]))
    for path in train_paths
]
train_groups = np.repeat(np.arange(len(train_paths)), participant_sizes)[known_train]

# Every training score comes from a model that did not see that participant.
walking_forest = model
walking_class_index = np.flatnonzero(walking_forest.classes_ == 1).item()
validation_scores = cross_val_predict(
    clone(walking_forest),
    X_train_walking,
    y_train_walking,
    groups=train_groups,
    cv=GroupKFold(n_splits=3),
    method="predict_proba",
)[:, walking_class_index]

precision, recall, thresholds = sklearn.metrics.precision_recall_curve(
    y_train_walking, validation_scores
)
# The final precision/recall point has no corresponding threshold.
precision, recall = precision[:-1], recall[:-1]
validation_f1 = np.divide(
    2 * precision * recall,
    precision + recall,
    out=np.zeros_like(precision),
    where=(precision + recall) > 0,
)
# If F1 ties, use the higher threshold.
best_index = np.flatnonzero(validation_f1 == validation_f1.max())[-1]
walking_threshold = thresholds[best_index]
print(f"Selected walking threshold: {walking_threshold:.3f} (validation F1: {validation_f1[best_index]:.3f})")

# Use the forest already fitted on the full training split.
test_scores = walking_forest.predict_proba(X_test_walking)[:, walking_class_index]

# Refit the notebook's decision tree baseline for this comparison.
baseline_tree = sklearn.tree.DecisionTreeClassifier(criterion=crit)
baseline_tree.fit(X_train_walking, y_train_walking)
comparison_predictions = {
    "Decision tree (refit)": baseline_tree.predict(X_test_walking),
    "Random forest (default)": walking_forest.predict(X_test_walking),
    "Random forest (tuned)": (test_scores >= walking_threshold).astype(np.int8),
}

comparison = pd.DataFrame.from_dict(
    {
        name: {
            "Walking recall": sklearn.metrics.recall_score(y_test_walking, predictions, zero_division=0),
            "Walking precision": sklearn.metrics.precision_score(y_test_walking, predictions, zero_division=0),
            "Walking F1": sklearn.metrics.f1_score(y_test_walking, predictions, zero_division=0),
            "Balanced accuracy": sklearn.metrics.balanced_accuracy_score(y_test_walking, predictions),
        }
        for name, predictions in comparison_predictions.items()
    },
    orient="index",
)
display(comparison.style.format("{:.1%}"))

tuned_conf = sklearn.metrics.confusion_matrix(
    y_test_walking, comparison_predictions["Random forest (tuned)"], labels=[0, 1]
)
plot_walking_confusion_matrix(tuned_conf, f"Walking random forest at threshold {walking_threshold:.3f}")
plt.show()
```

Output:

```text
Selected walking threshold: 0.370 (validation F1: 0.488)

NameError: name 'plot_walking_confusion_matrix' is not defined
```
