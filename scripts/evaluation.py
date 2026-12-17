"""Shared error calculations for historical probability comparisons."""

from collections import defaultdict

import numpy as np


def binary_losses(labels, probabilities):
    return -np.log(np.where(labels, probabilities, 1 - probabilities))


def paired_interval(days, differences):
    """Resample whole event dates and report a paired 95% interval."""
    by_day = defaultdict(list)
    for day, difference in zip(days, differences, strict=True):
        by_day[day].append(difference)
    aggregates = np.array([(sum(by_day[day]), len(by_day[day])) for day in sorted(by_day)])
    rng = np.random.default_rng(20261216)
    draws = rng.integers(0, len(aggregates), size=(5000, len(aggregates)))
    totals = aggregates[draws].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()
