"""metrics.py -- calibration and selective-prediction metrics.

Shared by steps/calibrate.py and steps/evaluate.py. All functions take
a (n_items, n_options) array of predicted probabilities (rows need not
be the same width across items in the source data, but by the time
features are extracted every item is padded to MAX_OPTIONS with a mask;
the probabilities passed here must already have invalid options zeroed
and be renormalized -- see decision_head.predict_probs).
"""

import numpy as np


def ece_score(probs, labels, n_bins=15):
    """Expected calibration error on the top-1 confidence, equal-width bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = (conf > edges[b]) & (conf <= edges[b + 1])
        if in_bin.sum() > 0:
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def brier_score(probs, labels):
    """Multiclass Brier score: mean over items of sum_k (p_k - y_k)^2."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def accuracy(probs, labels):
    return float((probs.argmax(axis=1) == labels).mean())


def risk_coverage(probs, labels, coverages=(1.0, 0.9, 0.8, 0.7)):
    """Accuracy among the most-confident `coverage` fraction of items.

    This is the abstention evaluation: at 70% coverage the model answers
    only its 70% most confident questions and abstains on the rest.
    Returns a list of (coverage, accuracy_on_covered, mean_threshold).
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels)
    order = np.argsort(-conf)
    rows = []
    for cov in coverages:
        k = max(1, int(round(cov * len(labels))))
        keep = order[:k]
        rows.append((cov, float(correct[keep].mean()), float(conf[keep].min())))
    return rows
