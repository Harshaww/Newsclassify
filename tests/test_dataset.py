import numpy as np
import torch

from src.data.dataset import class_weights
from src.evaluate import score, tune_thresholds

LABELS = ["a", "b", "c"]


def test_class_weights_favor_rare_labels():
    labels = np.array([[1, 0, 0]] * 90 + [[0, 1, 0]] * 9 + [[0, 0, 1]] * 1, dtype=np.float32)
    weights = class_weights(labels, cap=10.0)

    assert weights[2] > weights[1] > weights[0]
    assert torch.all(weights <= 10.0)
    assert torch.all(weights >= 1.0)


def test_class_weights_handle_absent_labels():
    labels = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.float32)
    weights = class_weights(labels, cap=10.0)

    assert not torch.isnan(weights).any()
    assert not torch.isinf(weights).any()


def test_tuned_thresholds_beat_flat_half():
    rng = np.random.default_rng(0)
    targets = np.zeros((300, 3), dtype=int)
    targets[:150, 0] = 1
    targets[:40, 1] = 1
    targets[:8, 2] = 1

    # Rare labels get systematically low probabilities, which a 0.5 cutoff misses.
    probs = rng.uniform(0.0, 0.3, size=(300, 3))
    probs[targets == 1] += 0.25

    thresholds = tune_thresholds(probs, targets)
    tuned = score(probs, targets, thresholds, LABELS)["macro_f1"]
    flat = score(probs, targets, np.full(3, 0.5), LABELS)["macro_f1"]

    assert tuned >= flat


def test_thresholds_stay_in_grid_range():
    targets = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
    probs = np.array([[0.9, 0.1, 0.7], [0.2, 0.8, 0.1], [0.6, 0.7, 0.2]])

    thresholds = tune_thresholds(probs, targets)

    assert thresholds.shape == (3,)
    assert np.all((thresholds >= 0.05) & (thresholds <= 0.95))
