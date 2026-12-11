# Archived notebook: `decision_tree.ipynb`

Archived from commit `8ca4bce`. Restore the original file (with figures) with:

```sh
git show 8ca4bce:decision_tree.ipynb > decision_tree.ipynb
```

Below: every cell in order. Markdown cells are quoted; code cells are shown as code, followed by their saved text output (truncated to 40 lines; figures and styled tables omitted).

---

> # Walking decision tree

> ## 1. Import the tools

**Cell 3**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
)
from data_preparation import prepare_walking_data, prepare_outdoors_data, prepare_phone_in_pocket_data, load_data_set
```

> ## 2. Prepare the walking data
>
> The shared function uses the same 170 phone features and seed-42 participant
> split as the group notebook. It removes unknown walking labels separately
> from each split and keeps missing sensor values unchanged.
>
> This loads all participant files into memory.

**Cell 5**

```python
data = prepare_walking_data()
X_train_walking = data["X_train_walking"]
y_train_walking = data["y_train_walking"]
X_test_walking = data["X_test_walking"]
y_test_walking = data["y_test_walking"]

print(f"Training participants: {len(data['train_paths'])}")
print(f"Test participants: {len(data['test_paths'])}")
print(f"Phone features: {len(data['feature_cols'])}")
print(f"Known training labels: {len(y_train_walking):,} of {data['train_rows_before_filter']:,}")
print(f"Known test labels: {len(y_test_walking):,} of {data['test_rows_before_filter']:,}")
```

Output:

```text
Training participants: 48
Test participants: 12
Phone features: 170
Known training labels: 245,109 of 305,008
Known test labels: 61,485 of 72,338
```

> ## 3. Define the decision tree

**Cell 7**

```python
crit = "entropy"
depth = None
tree_model = DecisionTreeClassifier(
    criterion=crit,
    max_depth=depth,
    min_samples_split=2,
)
```

> ## 4. Train
> Learn the questions and thresholds from training participants only.

**Cell 9**

```python
tree_model.fit(X_train_walking, y_train_walking)
```

Output:

```text
DecisionTreeClassifier(criterion='entropy')
```

> ## 5. Predict and evaluate

**Cell 11**

```python
y_pred = tree_model.predict(X_test_walking)
conf = confusion_matrix(y_test_walking, y_pred, labels=[0, 1])

scores = pd.DataFrame([{
    "Walking recall": recall_score(y_test_walking, y_pred, zero_division=0),
    "Walking precision": precision_score(y_test_walking, y_pred, zero_division=0),
    "Walking F1": f1_score(y_test_walking, y_pred, zero_division=0),
    "Balanced accuracy": balanced_accuracy_score(y_test_walking, y_pred),
}], index=["Decision tree"])
display(scores.style.format("{:.1%}"))
```

> ## 6. Plot the confusion matrix
> Rows are actual labels; columns are predictions. Percentages are within each actual-label row.

**Cell 13**

```python
row_totals = conf.sum(axis=1, keepdims=True)
rates = np.divide(
    conf, row_totals,
    out=np.zeros_like(conf, dtype=float),
    where=row_totals != 0,
)
disp = ConfusionMatrixDisplay(
    rates, display_labels=["Not walking", "Walking"]
)
disp.plot(values_format=".1%", im_kw={"vmin": 0, "vmax": 1})
for (row, col), count in np.ndenumerate(conf):
    disp.text_[row, col].set_text(f"{count:,}\n({rates[row, col]:.1%})")
colorbar = disp.im_.colorbar
colorbar.set_label("Share of true-label row")
colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
disp.ax_.set_title("Walking decision tree on held-out participants")
disp.figure_.tight_layout()
plt.show()
```

Output:

```text
[figure]
```

> ## Next experiment: maximum depth
>
> Compare maximum depths while keeping minimum leaf size unchanged.

> ## 7. Keep each participant together for validation
>
> Track which participant each training row belongs to so their observations stay together during validation.

**Cell 17**

```python
from sklearn.model_selection import GroupKFold

walking_label = "label:FIX_walking"
participant_sizes = [
    pd.read_csv(path, usecols=[walking_label])[walking_label].notna().sum()
    for path in data["train_paths"]
]
train_groups = np.repeat(np.arange(len(data["train_paths"])), participant_sizes)
assert len(train_groups) == len(y_train_walking)

cv = GroupKFold(n_splits=3)
print(f"Validation uses {len(participant_sizes)} training participants in 3 folds.")
```

Output:

```text
Validation uses 48 training participants in 3 folds.
```

> ## 8. Compare a few depths
>
> Compare depths 3, 5, 10, and unlimited using three validation folds drawn only from the training participants.

**Cell 19**

```python
depths = [3, 5, 10, None]
results = []

for depth in depths:
    train_f1 = []
    validation_f1 = []
    validation_recall = []
    validation_precision = []
    validation_accuracy = []

    for train_index, validation_index in cv.split(
        X_train_walking, y_train_walking, groups=train_groups
    ):
        model = DecisionTreeClassifier(
            criterion=crit,
            max_depth=depth,
            min_samples_split=2,
            random_state=42,
        )
        model.fit(X_train_walking[train_index], y_train_walking[train_index])

        train_pred = model.predict(X_train_walking[train_index])
        validation_pred = model.predict(X_train_walking[validation_index])
        validation_labels = y_train_walking[validation_index]

        train_f1.append(f1_score(y_train_walking[train_index], train_pred, zero_division=0))
        validation_f1.append(f1_score(validation_labels, validation_pred, zero_division=0))
        validation_recall.append(recall_score(validation_labels, validation_pred, zero_division=0))
        validation_precision.append(precision_score(validation_labels, validation_pred, zero_division=0))
        validation_accuracy.append(balanced_accuracy_score(validation_labels, validation_pred))

    results.append({
        "Maximum depth": str(depth) if depth is not None else "Unlimited",
        "Training F1": np.mean(train_f1),
        "Validation F1": np.mean(validation_f1),
        "Validation recall": np.mean(validation_recall),
        "Validation precision": np.mean(validation_precision),
        "Validation balanced accuracy": np.mean(validation_accuracy),
    })
    print(f"Finished depth {depth}: validation F1 = {np.mean(validation_f1):.1%}")

comparison = pd.DataFrame(results).set_index("Maximum depth")
display(comparison.style.format("{:.1%}"))
```

Output:

```text
Finished depth 3: validation F1 = 44.6%
Finished depth 5: validation F1 = 40.2%
Finished depth 10: validation F1 = 38.7%

KeyboardInterrupt:
```

> ## 9. Identify the best validation result
>
> Select the depth with the highest average validation F1 score.

**Cell 21**

```python
best_depth_label = comparison["Validation F1"].idxmax()
best_depth = None if best_depth_label == "Unlimited" else int(best_depth_label)
print(f"Best tested depth by mean validation F1: {best_depth_label}")
print(f"Mean validation F1: {comparison.loc[best_depth_label, 'Validation F1']:.1%}")
```

Output:

```text
NameError: name 'comparison' is not defined
```

> ## 10. Compare minimum leaf sizes
>
> Compare minimum leaf sizes of 1, 10, 50, and 100 at depth 3 using the same training-participant validation folds.

**Cell 24**

```python
leaf_sizes = [1, 10, 50, 100]
leaf_results = []
depth = 3

for leaf_size in leaf_sizes:
    train_f1 = []
    validation_f1 = []
    validation_recall = []
    validation_precision = []
    validation_accuracy = []

    for train_index, validation_index in cv.split(
        X_train_walking, y_train_walking, groups=train_groups
    ):
        model = DecisionTreeClassifier(
            criterion=crit,
            max_depth=depth,
            min_samples_split=2,
            min_samples_leaf=leaf_size,
            random_state=42,
        )
        model.fit(X_train_walking[train_index], y_train_walking[train_index])

        train_pred = model.predict(X_train_walking[train_index])
        validation_pred = model.predict(X_train_walking[validation_index])
        validation_labels = y_train_walking[validation_index]

        train_f1.append(f1_score(y_train_walking[train_index], train_pred, zero_division=0))
        validation_f1.append(f1_score(validation_labels, validation_pred, zero_division=0))
        validation_recall.append(recall_score(validation_labels, validation_pred, zero_division=0))
        validation_precision.append(precision_score(validation_labels, validation_pred, zero_division=0))
        validation_accuracy.append(balanced_accuracy_score(validation_labels, validation_pred))

    leaf_results.append({
        "Minimum leaf size": leaf_size,
        "Training F1": np.mean(train_f1),
        "Validation F1": np.mean(validation_f1),
        "Validation recall": np.mean(validation_recall),
        "Validation precision": np.mean(validation_precision),
        "Validation balanced accuracy": np.mean(validation_accuracy),
    })
    print(f"Finished leaf size {leaf_size}: validation F1 = {np.mean(validation_f1):.1%}")

leaf_comparison = pd.DataFrame(leaf_results).set_index("Minimum leaf size")
display(leaf_comparison.style.format("{:.1%}"))
```

Output:

```text
Finished leaf size 1: validation F1 = 44.6%
Finished leaf size 10: validation F1 = 44.6%
Finished leaf size 50: validation F1 = 44.6%
Finished leaf size 100: validation F1 = 44.6%
```

> ## 11. Identify the best leaf size
>
> Select the leaf size with the highest average validation F1 score, keeping the smaller size if scores tie.

**Cell 26**

```python
best_leaf_size = int(leaf_comparison["Validation F1"].idxmax())
print(f"Best tested minimum leaf size at depth 3: {best_leaf_size}")
print(f"Mean validation F1: {leaf_comparison.loc[best_leaf_size, 'Validation F1']:.1%}")
```

Output:

```text
Best tested minimum leaf size at depth 3: 1
Mean validation F1: 44.6%
```

> ## 12. Compare depth and leaf size together
>
> Compare nine depth and leaf-size combinations using the same three validation folds, for 27 tree fits in total.

**Cell 29**

```python
depths = [3, 5, 10]
leaf_sizes = [1, 100, 1000]
joint_results = []

for depth in depths:
    for leaf_size in leaf_sizes:
        train_f1 = []
        validation_f1 = []
        validation_recall = []
        validation_precision = []
        validation_accuracy = []

        for train_index, validation_index in cv.split(
            X_train_walking, y_train_walking, groups=train_groups
        ):
            model = DecisionTreeClassifier(
                criterion=crit,
                max_depth=depth,
                min_samples_split=2,
                min_samples_leaf=leaf_size,
                random_state=42,
            )
            model.fit(X_train_walking[train_index], y_train_walking[train_index])

            train_pred = model.predict(X_train_walking[train_index])
            validation_pred = model.predict(X_train_walking[validation_index])
            validation_labels = y_train_walking[validation_index]

            train_f1.append(f1_score(y_train_walking[train_index], train_pred, zero_division=0))
            validation_f1.append(f1_score(validation_labels, validation_pred, zero_division=0))
            validation_recall.append(recall_score(validation_labels, validation_pred, zero_division=0))
            validation_precision.append(precision_score(validation_labels, validation_pred, zero_division=0))
            validation_accuracy.append(balanced_accuracy_score(validation_labels, validation_pred))

        joint_results.append({
            "Maximum depth": depth,
            "Minimum leaf size": leaf_size,
            "Training F1": np.mean(train_f1),
            "Validation F1": np.mean(validation_f1),
            "Validation recall": np.mean(validation_recall),
            "Validation precision": np.mean(validation_precision),
            "Validation balanced accuracy": np.mean(validation_accuracy),
        })
        print(f"Finished depth {depth}, leaf size {leaf_size}: validation F1 = {np.mean(validation_f1):.1%}")

joint_comparison = pd.DataFrame(joint_results)
display(joint_comparison.style.format({
    "Training F1": "{:.1%}",
    "Validation F1": "{:.1%}",
    "Validation recall": "{:.1%}",
    "Validation precision": "{:.1%}",
    "Validation balanced accuracy": "{:.1%}",
}))
```

Output:

```text
Finished depth 3, leaf size 1: validation F1 = 44.6%
Finished depth 3, leaf size 100: validation F1 = 44.6%
Finished depth 3, leaf size 1000: validation F1 = 38.0%
Finished depth 5, leaf size 1: validation F1 = 40.2%
Finished depth 5, leaf size 100: validation F1 = 41.6%
Finished depth 5, leaf size 1000: validation F1 = 39.2%
Finished depth 10, leaf size 1: validation F1 = 39.2%
Finished depth 10, leaf size 100: validation F1 = 42.3%
Finished depth 10, leaf size 1000: validation F1 = 39.2%
```

> ## 13. Identify the best combination
>
> Select the highest average validation F1, keeping the first tested combination if scores tie.

**Cell 31**

```python
best_index = joint_comparison["Validation F1"].idxmax()
best_joint_depth = int(joint_comparison.loc[best_index, "Maximum depth"])
best_joint_leaf_size = int(joint_comparison.loc[best_index, "Minimum leaf size"])

print(f"Best tested combination: depth {best_joint_depth}, minimum leaf size {best_joint_leaf_size}")
print(f"Mean validation F1: {joint_comparison.loc[best_index, 'Validation F1']:.1%}")
```

Output:

```text
Best tested combination: depth 3, minimum leaf size 1
Mean validation F1: 44.6%
```

> ## 14. What we learned
>
> We tested smaller trees because the unlimited tree fit the training data much better than it performed on unseen participants. We compared maximum depths first, then minimum leaf sizes, and finally both settings together using the same three participant-grouped validation folds.
>
> Depth 3 with a minimum leaf size of 1 had the highest average validation F1 at 44.6%, tied with a leaf size of 100. It detected about 35% of actual walking observations, so many walks were still missed. Larger leaves helped some deeper trees, but none beat the depth-3 result.
>
> We will stop expanding this search and keep these settings as our selected candidate. These are validation results; we have not yet evaluated the selected tree on the test set.

> ## 15. Get validation walking probabilities
>
> Train the selected tree on two participant groups and save walking probabilities for the remaining group.

**Cell 36**

```python
validation_probabilities = []
validation_labels_by_fold = []

for train_index, validation_index in cv.split(
    X_train_walking, y_train_walking, groups=train_groups
):
    model = DecisionTreeClassifier(
        criterion=crit,
        max_depth=best_joint_depth,
        min_samples_split=2,
        min_samples_leaf=best_joint_leaf_size,
        random_state=42,
    )
    model.fit(X_train_walking[train_index], y_train_walking[train_index])
    walking_column = list(model.classes_).index(1)
    probabilities = model.predict_proba(X_train_walking[validation_index])[:, walking_column]
    validation_probabilities.append(probabilities)
    validation_labels_by_fold.append(y_train_walking[validation_index])

print("Saved walking probabilities for all three validation folds.")
```

Output:

```text
Saved walking probabilities for all three validation folds.
```

> ## 16. Compare probability cutoffs
>
> Compare cutoffs using average validation scores, including the usual 0.5 cutoff for reference.

**Cell 38**

```python
cutoffs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
cutoff_results = []

for cutoff in cutoffs:
    validation_f1 = []
    validation_recall = []
    validation_precision = []
    validation_accuracy = []

    for probabilities, validation_labels in zip(
        validation_probabilities, validation_labels_by_fold
    ):
        validation_pred = (probabilities > cutoff).astype(int)
        validation_f1.append(f1_score(validation_labels, validation_pred, zero_division=0))
        validation_recall.append(recall_score(validation_labels, validation_pred, zero_division=0))
        validation_precision.append(precision_score(validation_labels, validation_pred, zero_division=0))
        validation_accuracy.append(balanced_accuracy_score(validation_labels, validation_pred))

    cutoff_results.append({
        "Cutoff": cutoff,
        "Validation F1": np.mean(validation_f1),
        "Validation recall": np.mean(validation_recall),
        "Validation precision": np.mean(validation_precision),
        "Validation balanced accuracy": np.mean(validation_accuracy),
    })

cutoff_comparison = pd.DataFrame(cutoff_results).set_index("Cutoff")
display(cutoff_comparison.style.format("{:.1%}"))
```

> ## 17. Select the cutoff
>
> Select the highest average validation F1, keeping the lowest tested cutoff if scores tie.

**Cell 40**

```python
best_cutoff = float(cutoff_comparison["Validation F1"].idxmax())
print(f"Selected tree: depth {best_joint_depth}, minimum leaf size {best_joint_leaf_size}")
print(f"Predict walking when its probability is greater than {best_cutoff:.1f}.")
print(f"Mean validation F1: {cutoff_comparison.loc[best_cutoff, 'Validation F1']:.1%}")
```

Output:

```text
Selected tree: depth 3, minimum leaf size 1
Predict walking when its probability is greater than 0.3.
Mean validation F1: 46.7%
```

> ## 18. Plot the validation confusion matrix
>
> Combine the three validation folds at the selected cutoff, so these percentages describe all validation observations together rather than the earlier average of fold scores.

**Cell 43**

```python
validation_labels = np.concatenate(validation_labels_by_fold)
validation_scores = np.concatenate(validation_probabilities)
validation_pred = (validation_scores > best_cutoff).astype(int)
validation_conf = confusion_matrix(validation_labels, validation_pred, labels=[0, 1])

row_totals = validation_conf.sum(axis=1, keepdims=True)
rates = np.divide(
    validation_conf, row_totals,
    out=np.zeros_like(validation_conf, dtype=float),
    where=row_totals != 0,
)
disp = ConfusionMatrixDisplay(
    rates, display_labels=["Not walking", "Walking"]
)
disp.plot(values_format=".1%", im_kw={"vmin": 0, "vmax": 1})
for (row, col), count in np.ndenumerate(validation_conf):
    disp.text_[row, col].set_text(f"{count:,}\n({rates[row, col]:.1%})")
colorbar = disp.im_.colorbar
colorbar.set_label("Share of true-label row")
colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
disp.ax_.set_title(f"Decision tree validation predictions: cutoff {best_cutoff:.1f}")
disp.figure_.tight_layout()
plt.show()
```

Output:

```text
[figure]
```

> ## 19. Select sensor groups
>
> Select column positions for accelerometer only, gyroscope only, both sensors, and all phone features.

**Cell 46**

```python
feature_cols = data["feature_cols"]

accelerometer_columns = [
    index for index, column in enumerate(feature_cols)
    if column.startswith("raw_acc:")
]
gyroscope_columns = [
    index for index, column in enumerate(feature_cols)
    if column.startswith("proc_gyro:")
]

sensor_groups = {
    "Accelerometer only": accelerometer_columns,
    "Gyroscope only": gyroscope_columns,
    "Accelerometer and gyroscope": accelerometer_columns + gyroscope_columns,
    "All phone features": list(range(len(feature_cols))),
}

for name, columns in sensor_groups.items():
    print(f"{name}: {len(columns)} features")
```

Output:

```text
Accelerometer only: 26 features
Gyroscope only: 26 features
Accelerometer and gyroscope: 52 features
All phone features: 170 features
```

> ## 20. Compare sensor groups
>
> Compare four sensor sets at cutoffs 0.5 and 0.3 using depth 3, minimum leaf size 1, and the same three participant validation folds; saved outputs need a rerun to include gyroscope only.

**Cell 49**

```python
sensor_cutoffs = [0.5, 0.3]
sensor_results = []

for name, columns in sensor_groups.items():
    X_sensor = X_train_walking[:, columns]
    sensor_probabilities = []
    sensor_labels = []

    for train_index, validation_index in cv.split(
        X_sensor, y_train_walking, groups=train_groups
    ):
        model = DecisionTreeClassifier(
            criterion=crit,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
        )
        model.fit(X_sensor[train_index], y_train_walking[train_index])
        walking_column = list(model.classes_).index(1)
        probabilities = model.predict_proba(X_sensor[validation_index])[:, walking_column]
        sensor_probabilities.append(probabilities)
        sensor_labels.append(y_train_walking[validation_index])

    for cutoff in sensor_cutoffs:
        validation_f1 = []
        validation_recall = []
        validation_precision = []
        validation_accuracy = []

        for probabilities, validation_labels in zip(sensor_probabilities, sensor_labels):
            validation_pred = (probabilities > cutoff).astype(int)
            validation_f1.append(f1_score(validation_labels, validation_pred, zero_division=0))
            validation_recall.append(recall_score(validation_labels, validation_pred, zero_division=0))
            validation_precision.append(precision_score(validation_labels, validation_pred, zero_division=0))
            validation_accuracy.append(balanced_accuracy_score(validation_labels, validation_pred))

        sensor_results.append({
            "Sensor group": name,
            "Features": len(columns),
            "Cutoff": cutoff,
            "Validation F1": np.mean(validation_f1),
            "Validation recall": np.mean(validation_recall),
            "Validation precision": np.mean(validation_precision),
            "Validation balanced accuracy": np.mean(validation_accuracy),
        })
    print(f"Finished {name} at both cutoffs.")

sensor_comparison = pd.DataFrame(sensor_results)
display(sensor_comparison.style.format({
    "Cutoff": "{:.1f}",
    "Validation F1": "{:.1%}",
    "Validation recall": "{:.1%}",
    "Validation precision": "{:.1%}",
    "Validation balanced accuracy": "{:.1%}",
}))
```

Output:

```text
Finished Accelerometer only at both cutoffs.
Finished Gyroscope only at both cutoffs.
Finished Accelerometer and gyroscope at both cutoffs.
Finished All phone features at both cutoffs.
```

> ## 21. Sensor findings so far
>
> At cutoff 0.3, mean validation balanced accuracy was 70.7% for accelerometer only, 71.3% for gyroscope only, 72.3% for both, and 71.0% for all phone features, so either single sensor met our five-percentage-point target with 26 instead of 170 features, though these small validation differences do not establish a reliable winner or the smallest possible sensor set.

> ## 22. Evaluate fixed settings on test participants
>
> Train each sensor model on all training participants with depth 3, minimum leaf size 1, and cutoff 0.3, then evaluate on the previously examined test set without further tuning.

**Cell 52**

```python
test_cutoff = 0.3
test_results = []

for name, columns in sensor_groups.items():
    test_model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )
    test_model.fit(X_train_walking[:, columns], y_train_walking)
    walking_column = list(test_model.classes_).index(1)
    test_probabilities = test_model.predict_proba(X_test_walking[:, columns])[:, walking_column]
    test_pred = (test_probabilities > test_cutoff).astype(int)

    test_results.append({
        "Sensor group": name,
        "Features": len(columns),
        "Test recall": recall_score(y_test_walking, test_pred, zero_division=0),
        "Test precision": precision_score(y_test_walking, test_pred, zero_division=0),
        "Test F1": f1_score(y_test_walking, test_pred, zero_division=0),
        "Test balanced accuracy": balanced_accuracy_score(y_test_walking, test_pred),
    })
    print(f"Finished test evaluation: {name}")

test_comparison = pd.DataFrame(test_results)
all_phone_accuracy = test_comparison.loc[
    test_comparison["Sensor group"] == "All phone features", "Test balanced accuracy"
].iloc[0]
test_comparison["Balanced accuracy difference (percentage points)"] = (
    test_comparison["Test balanced accuracy"] - all_phone_accuracy
) * 100

display(test_comparison.style.format({
    "Test recall": "{:.1%}",
    "Test precision": "{:.1%}",
    "Test F1": "{:.1%}",
    "Test balanced accuracy": "{:.1%}",
    "Balanced accuracy difference (percentage points)": "{:+.1f}",
}))
```

Output:

```text
Executed in a separate Python process using the ml-assignment environment.

               Sensor group  Features  Test recall  Test precision  Test F1  Test balanced accuracy  Balanced accuracy difference (percentage points)
         Accelerometer only        26     0.554145        0.421528 0.478824                0.752705                                          1.966142
             Gyroscope only        26     0.556846        0.406466 0.469918                0.752368                                          1.932430
Accelerometer and gyroscope        52     0.495274        0.500546 0.497896                0.731802                                         -0.124210
         All phone features       170     0.491493        0.553528 0.520669                0.733044                                          0.000000
```
