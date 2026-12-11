# Archived notebook: `walking_classifier_chain.ipynb`

Archived from commit `8ca4bce`. Restore the original file (with figures) with:

```sh
git show 8ca4bce:walking_classifier_chain.ipynb > walking_classifier_chain.ipynb
```

Below: every cell in order. Markdown cells are quoted; code cells are shown as code, followed by their saved text output (truncated to 40 lines; figures and styled tables omitted).

---

> # Idea
>
> Pass in evidence and predicted value from one label, to help predict the next. An example would be, if we predict phone in pocket and outdoors. This information could be use to better predict walking.

**Cell 2**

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
from data_preparation import prepare_chain_data
```

**Cell 3**

```python
data = prepare_chain_data()
X_train, X_test = data["X_train"], data["X_test"]
train_labels, test_labels = data["train_labels"], data["test_labels"]
train_groups, test_groups = data["train_groups"], data["test_groups"]

# Use the mask for the label being fitted. Keep the shared row order for prediction.
train_known = train_labels.notna()
test_known = test_labels.notna()
pd.DataFrame({"known train rows": train_known.sum(), "known test rows": test_known.sum()})
```

> ## Generate context probabilities
>
> Each training probability comes from a tree fitted on other participants. Both context trees predict on every known walking row, including rows with unknown context labels.

**Cell 5**

```python
from sklearn.model_selection import GroupKFold

walking_train = train_known["walking"].to_numpy()
walking_test = test_known["walking"].to_numpy()
X_train_walking = X_train[walking_train]
X_test_walking = X_test[walking_test]
y_train_walking = train_labels.loc[walking_train, "walking"].to_numpy()
y_test_walking = test_labels.loc[walking_test, "walking"].to_numpy()

context_labels = ["outdoors", "phone_in_pocket"]
train_context = np.full((len(X_train), len(context_labels)), np.nan, dtype=np.float32)
test_context = np.empty((len(X_test_walking), len(context_labels)), dtype=np.float32)

def make_tree():
    return DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=42)

folds = GroupKFold(n_splits=5)
for fit_rows, validation_rows in folds.split(X_train, groups=train_groups):
    prediction_rows = validation_rows[walking_train[validation_rows]]
    for column, label in enumerate(context_labels):
        known_fit_rows = fit_rows[train_known[label].to_numpy()[fit_rows]]
        model = make_tree().fit(X_train[known_fit_rows], train_labels[label].iloc[known_fit_rows])
        train_context[prediction_rows, column] = model.predict_proba(X_train[prediction_rows])[:, 1]

for column, label in enumerate(context_labels):
    known = train_known[label].to_numpy()
    model = make_tree().fit(X_train[known], train_labels.loc[known, label])
    test_context[:, column] = model.predict_proba(X_test_walking)[:, 1]

assert np.isfinite(train_context[walking_train]).all()
X_train_chain = np.column_stack((X_train_walking, train_context[walking_train]))
X_test_chain = np.column_stack((X_test_walking, test_context))
```

> ## Compare walking trees
>
> Both walking trees use the same rows, tree settings and default decision rule. The second tree also receives the two context probabilities.

**Cell 7**

```python
results = {}
for name, train_features, test_features in (
    ("Sensors only", X_train_walking, X_test_walking),
    ("Sensors + context", X_train_chain, X_test_chain),
):
    model = make_tree().fit(train_features, y_train_walking)
    predictions = model.predict(test_features)
    results[name] = {
        "Precision": precision_score(y_test_walking, predictions, zero_division=0),
        "Recall": recall_score(y_test_walking, predictions),
        "F1": f1_score(y_test_walking, predictions),
        "Balanced accuracy": balanced_accuracy_score(y_test_walking, predictions),
    }

comparison = pd.DataFrame.from_dict(results, orient="index")
comparison.round(4)
```

> # Summary
>
> There is no apparent gain from using probability chains for the walking decision tree. This is likely due to the fact at a depth of 3-5, the tree is able to find relevant patterns in its own data and does not need the previous predictions. This approach could be useful if we wanted to decrease depth further to save on compute
