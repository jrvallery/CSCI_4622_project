# Archive of retired notebooks

On 2026-12-10 the project was narrowed to three model notebooks:

| Notebook | Model | Labels |
| --- | --- | --- |
| `logistic_regression.ipynb` | One logistic regression per label, `C` tuned per sensor set | All 51 |
| `mlp.ipynb` | One multilabel neural network, hidden layers and dropout tuned per sensor set | All 51 |
| `walking_decision_tree.ipynb` | Decision tree, depth and leaf size tuned per sensor set | Walking |

All three share `data_preparation.py` (participant split, validation
participants, sensor sets, missing-value filling, scaling) and `evaluation.py`
(scores, cutoffs, plots), and save tables and figures to `results/<model>/`.

The notebooks below were retired. Each `.md` file in this folder holds the
notebook's full code and saved text output, so nothing is lost even without
git. To get an original `.ipynb` back (with figures):

```sh
git show 8ca4bce:<notebook>.ipynb > <notebook>.ipynb
```

## What happened to each notebook

### `load_data.ipynb` → removed

Archive: [load_data.md](load_data.md) (last committed version).

- **What it did:** loaded and explored the data, split participants (the same
  seed-42 split `data_preparation.py` uses), filtered unknown walking labels,
  then trained an unlimited-depth decision tree and a 100-tree random forest on
  walking. The committed version also tuned the forest's walking threshold by
  grouped cross-validation F1; that cell was deleted from the working copy
  before the cleanup and survives only in the archive.
- **Results (walking, test participants):** untuned tree 66.3% balanced
  accuracy and 31.7% F1; random forest 67.8% balanced accuracy and 48.5% F1;
  the last saved refit-tree comparison showed 33.0% F1 and 66.6% balanced
  accuracy.
- **Why removed:** loading now lives in `data_preparation.py`, and the
  unlimited-depth models overfit and were slow. Its confusion-matrix plot
  function moved unchanged into `evaluation.py`.

### `decision_tree.ipynb` → replaced by `walking_decision_tree.ipynb`

Archive: [decision_tree.md](decision_tree.md).

- **What it did:** the team's walking tree search with participant-grouped
  3-fold validation over depth (3, 5, 10, unlimited) and minimum leaf size,
  a cutoff chosen by validation F1, a sensor-group comparison, and a test
  evaluation of the fixed settings.
- **Results:** depth 3 with leaf size 1 was best (44.6% validation F1); deeper
  and unlimited trees generalized worse. At cutoff 0.3 on test participants:
  73.3% balanced accuracy with all phone features, 75.3% accelerometer only,
  75.2% gyroscope only, 73.2% both.
- **Carried forward:** entropy splits, a bounded depth, tuning on participants
  the tree has not seen, and the sensor-group comparison. The new notebook
  tunes depth and leaf size for each sensor set on the shared validation
  participants, uses balanced class weights, and picks the cutoff by validation
  balanced accuracy (the project's target metric) instead of F1.

### `walking_classifier_chain.ipynb` → removed

Archive: [walking_classifier_chain.md](walking_classifier_chain.md).

- **Idea:** feed out-of-fold predicted probabilities for "outdoors" and "phone
  in pocket" into the walking tree as extra features (a classifier chain).
- **Result:** its own summary reports no apparent gain over the sensors-only
  tree at depth 3–5. No outputs were saved, so no numbers survive.
- **Why removed:** a negative result outside the three-model comparison. Its
  loader, `prepare_chain_data()`, is still in `data_preparation.py`.

### `neural_net_fresh.ipynb` (Jacob, branch `neural-net`) → merged, then split into `logistic_regression.ipynb` and `mlp.ipynb`

Archive: [neural_net_fresh.md](neural_net_fresh.md).

- **What it did:** all 51 labels with masked loss for unknown labels; a
  36/12/12 train/validation/test participant split (the same 12 test
  participants as the other notebooks); median imputation, scaling, and
  clipping to ±10; per-label cutoffs by validation balanced accuracy (0.5 when
  fewer than 20 positives or negatives); a per-label logistic regression
  baseline (`SGDClassifier`); four multilabel network configurations; and all
  16 combinations of accelerometer, gyroscope, magnetometer, and location.
- **Saved test results, averaged across 51 labels:** logistic regression 72.5%
  balanced accuracy and 27.4% F1; neural network on all phone features 75.0%
  balanced accuracy and 27.4% F1. No reduced sensor set was within 5 points on
  validation. The best reduced sets on validation were gyroscope + location
  (68.7%) and gyroscope + magnetometer + location (67.6%), against 74.4% for
  all phone features.
- **Carried forward:** the all-label setup, masking unknown labels, per-label
  positive weights capped at 20, per-label loss averaging, per-label cutoffs by
  validation balanced accuracy with the 20-example minimum, and macro-averaged
  scores. The logistic regression became `logistic_regression.ipynb` (now
  `LogisticRegression` with `C` tuned per sensor set) and the network became
  `mlp.ipynb` (hidden layers and dropout tuned per sensor set).
- **Not carried over:** the 16-combination sensor sweep (the notebooks use the
  five sensor sets from the project plan, which add phone state), input
  clipping, and the saved model files under `results/neural_net_fresh/`.

### `mlp.ipynb` draft and `walking_*` drafts

Earlier same-day drafts (a walking-only MLP and walking-only logistic
regression) were never committed and are replaced by the current notebooks.
