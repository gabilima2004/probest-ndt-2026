"""Data preparation helpers."""

import numpy as np

from ndt_analysis.core.data import chronological_split, loss_percent_to_counts


def test_chronological_split_keeps_order():
    train, test = chronological_split(np.arange(10), train_fraction=0.7)
    assert train.tolist() == list(range(7))
    assert test.tolist() == [7, 8, 9]


def test_loss_percent_to_counts_rounds_to_nearest_packet():
    assert loss_percent_to_counts(np.array([0.0, 0.26, 5.95]), packets=1000).tolist() == [0, 3, 60]
