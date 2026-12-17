"""Regression tests for identity joins and chronological feature generation."""

import sys
import json
import subprocess
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from features import advantages, timed_history
from train import LABELS, annual_coefficients, method_probabilities
from ufc_data import VERIFIED_IDENTITIES, read_snapshot


def model_coefficients(examples, year):
    eligible = [(bout, pair) for bout, pair in examples if bout.division and bout.method in LABELS]
    return annual_coefficients(eligible, year)


def check_browser_parity(bouts):
    model = json.loads(Path("public/model.json").read_text())
    division = model["roster"][0]["division"]
    first, second = [f for f in model["roster"] if f["division"] == division][:2]
    cases = [
        replace(bouts[-1], division=division, scheduled=rounds, winner=side)
        for rounds in (3, 5) for side in (0, 1)
    ]
    result = subprocess.run([
        "node", "--input-type=module", "-e", """
          import { readFileSync } from "node:fs"
          import { predict } from "./public/predict.mjs"
          const model = JSON.parse(readFileSync("public/model.json", "utf8"))
          const [a, b] = process.argv.slice(1).map(id => model.roster.find(f => f.id === id))
          console.log(JSON.stringify([3,5].map(rounds => predict(model,a,b,rounds))))
        """, first["id"], second["id"],
    ], check=True, capture_output=True, text=True)
    browser = json.loads(result.stdout)
    pair = first["features"], second["features"]
    for bout in cases:
        expected = method_probabilities(model["method"][str(bout.scheduled)], [(bout, pair)])[0]
        prediction = browser[0 if bout.scheduled == 3 else 1]
        side = prediction["probabilities"][bout.winner]
        conditional = [o["probability"] / side["probability"] for o in prediction["outcomes"]
                       if o["winner"] == side["winner"]]
        np.testing.assert_allclose(expected, conditional, atol=1e-12, rtol=0)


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
    assert "4e30f2761b6bd3b5" in by_id["64829a32c78ab656"].names
    assert fighters["4e30f2761b6bd3b5"].birth == date(1996, 8, 25)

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
    np.testing.assert_array_equal(model_coefficients(original, 2025), model_coefficients(changed_examples, 2025))
    changed_later = [
        replace(bout, winner=1 - bout.winner, stats=None)
        if bout.day.year >= 2026 and bout.winner is not None else bout for bout in bouts
    ]
    later_examples, _ = timed_history(changed_later, fighters)
    np.testing.assert_array_equal(model_coefficients(original, 2026), model_coefficients(later_examples, 2026))
    first, second = original[-1][1]
    np.testing.assert_array_equal(advantages(first, second), -np.asarray(advantages(second, first)))
    check_browser_parity(bouts)
    print("Passed identity, chronology, corner swap and Python/browser parity checks.")


if __name__ == "__main__":
    main()
