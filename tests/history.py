"""Regression tests for identity joins and chronological feature generation."""

import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from features import advantages, timed_history
from train import LABELS, TEST_START, TRAIN_END, winner_model
from ufc_data import VERIFIED_IDENTITIES, read_snapshot


def model_coefficients(examples):
    eligible = [(bout, pair) for bout, pair in examples if bout.division and bout.method in LABELS]
    return winner_model(
        [(bout, pair) for bout, pair in eligible if bout.day < TRAIN_END],
        [(bout, pair) for bout, pair in eligible if TRAIN_END <= bout.day < TEST_START],
    )


def main():
    bouts, fighters, report = read_snapshot(Path(".data/ufcstats"))
    assert report["duplicateURLRows"] == 25
    assert report["classlessHistoryBouts"] >= 87
    assert len(bouts) == len({bout.id for bout in bouts})
    by_id = {bout.id: bout for bout in bouts}
    for (bout_id, _), identity in VERIFIED_IDENTITIES.items():
        assert identity in by_id[bout_id].names
    fortune = "name:tyrell fortune"
    assert fortune in by_id["08d4e3864c44f8a5"].names
    assert fortune in by_id["5ffb251c6ea48b65"].names
    assert fighters[fortune].birth == date(1990, 7, 4)

    cutoff = date(2025, 1, 11)
    original, _ = timed_history(bouts, fighters)
    prefix, _ = timed_history([bout for bout in bouts if bout.day <= cutoff], fighters)
    assert prefix == original[:len(prefix)], "Later bouts altered earlier features"
    changed = [
        replace(bout, winner=1 - bout.winner, stats=None)
        if bout.day >= cutoff and bout.winner is not None else bout
        for bout in bouts
    ]
    changed_examples, _ = timed_history(changed, fighters)
    for (bout, pair), (altered, altered_pair) in zip(original, changed_examples):
        if bout.day == cutoff:
            assert pair == altered_pair, "Same-date results leaked into features"
        if bout.day <= cutoff:
            assert bout.id == altered.id
    np.testing.assert_array_equal(model_coefficients(original), model_coefficients(changed_examples))
    first, second = original[-1][1]
    np.testing.assert_array_equal(advantages(first, second), -np.asarray(advantages(second, first)))
    print("Passed pinned identity, classless history, corner swap and time-leakage regression checks.")


if __name__ == "__main__":
    main()
