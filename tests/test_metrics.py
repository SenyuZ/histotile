import numpy as np

from histotile import metrics as M


def test_multiclass_headline_metrics():
    classes = ["ADI", "BACK", "TUM"]
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 2, 0, 2, 1]
    m = M.compute_metrics(y_true, y_pred, classes)
    assert m["n_samples"] == 6
    assert 0.0 <= m["balanced_accuracy"] <= 1.0
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert set(m["per_class"]) == set(classes)


def test_perfect_predictions():
    classes = ["ADI", "BACK", "TUM"]
    y = [0, 1, 2, 0, 1, 2]
    m = M.compute_metrics(y, y, classes)
    assert m["balanced_accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_macro_auc_from_probabilities():
    classes = ["A", "B", "C"]
    y_true = [0, 1, 2, 0, 1, 2]
    # Confident, correct probabilities that sum to 1 per row -> AUC should be 1.0.
    raw = np.eye(3)[y_true] * 4 + 1
    y_prob = raw / raw.sum(axis=1, keepdims=True)
    assert np.allclose(y_prob.sum(axis=1), 1.0)
    m = M.compute_metrics(y_true, y_true, classes, y_prob=y_prob)
    assert m["macro_auc"] is not None
    assert m["macro_auc"] > 0.99


def test_macro_auc_none_without_probs():
    m = M.compute_metrics([0, 1], [0, 1], ["A", "B"])
    assert m["macro_auc"] is None
