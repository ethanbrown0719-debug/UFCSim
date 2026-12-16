"""Fit and backtest a portable UFC matchup model."""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import INTERACTIONS, advantages, timed_history
from ufc_data import DIVISIONS, IDENTITIES, SOURCE_COMMIT, fetch, read_snapshot


TRAIN_END = date(2024, 1, 1)
TEST_START = date(2025, 1, 1)
LABELS = ("decision", "ko", "submission")
CLASS_INDEX = {key: i for i, (key, _, _) in enumerate(DIVISIONS)}


def outcome(bout):
    return bout.method if bout.method == "decision" else f"{bout.method}-{bout.end_round}"


def winner_inputs(examples):
    return np.array([advantages(*pair) for _, pair in examples])


def method_inputs(bout, pair, side):
    first, second = pair[side], pair[1 - side]
    divisions = [float(i == CLASS_INDEX[bout.division]) for i in range(len(DIVISIONS))]
    return [*first, *second, *advantages(first, second), *divisions]


def accuracy(labels, probabilities):
    return float(np.mean(np.asarray(labels) == (np.asarray(probabilities) >= .5)))


def winner_metrics(labels, probabilities):
    return {
        "logLoss": log_loss(labels, probabilities, labels=[0, 1]),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "accuracy": accuracy(labels, probabilities),
        "auc": roc_auc_score(labels, probabilities),
    }


def fit_winner_weights(examples):
    x = winner_inputs(examples)
    y = np.array([fight.winner == 0 for fight, _ in examples], dtype=int)
    scale = StandardScaler(with_mean=False).fit(np.vstack((x, -x)))
    regression = LogisticRegression(C=.12, fit_intercept=False, max_iter=1500)
    regression.fit(scale.transform(np.vstack((x, -x))), np.concatenate((y, 1 - y)))
    return regression.coef_[0] / scale.scale_


def winner_model(train, calibration):
    scores = winner_inputs(calibration) @ fit_winner_weights(train)
    expected = np.array([fight.winner == 0 for fight, _ in calibration], dtype=int)
    scalar = minimize_scalar(lambda factor: log_loss(expected, expit(scores * factor)),
                             bounds=(0.25, 2), method="bounded").x
    return fit_winner_weights(train + calibration) * scalar


def annual_coefficients(examples, year):
    prior = [(bout, pair) for bout, pair in examples if bout.day.year < year - 1]
    calibration = [(bout, pair) for bout, pair in examples if bout.day.year == year - 1]
    return winner_model(prior, calibration)


def conditional_baseline(train, labels):
    overall = Counter(outcome(bout) for bout, _ in train)
    prior = np.array([overall[label] + 1 for label in labels], dtype=float)
    prior /= prior.sum()
    divisions = {key: Counter() for key in CLASS_INDEX}
    for bout, _ in train:
        divisions[bout.division][outcome(bout)] += 1
    baseline = {}
    for key, counts in divisions.items():
        weighed = np.array([counts[label] for label in labels]) + 35 * prior
        baseline[key] = (weighed / weighed.sum()).tolist()
    return baseline


def method_probabilities(model, examples):
    if model["type"] == "division":
        return np.array([model["division"][bout.division] for bout, _ in examples])
    inputs = np.array([method_inputs(bout, pair, bout.winner) for bout, pair in examples])
    scores = inputs @ np.asarray(model["weights"]).T + model["offsets"]
    weight = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weight / weight.sum(axis=1, keepdims=True)


def conditional_loss(predictor, examples):
    prob = method_probabilities(predictor, examples)
    indices = {label: i for i, label in enumerate(predictor["labels"])}
    actual = [indices[outcome(bout)] for bout, _ in examples]
    return float(-np.log(prob[np.arange(len(examples)), actual]).mean())


def method_model(train, calibration, rounds):
    training = [(bout, pair) for bout, pair in train if bout.scheduled == rounds]
    validation = [(bout, pair) for bout, pair in calibration if bout.scheduled == rounds]
    labels = np.unique([outcome(bout) for bout, _ in training]).tolist()
    baseline = {"type": "division", "labels": labels, "division": conditional_baseline(training, labels)}
    if {outcome(bout) for bout, _ in validation} - set(labels):
        raise ValueError(f"Calibration data includes unknown {rounds}-round classes")
    inputs = np.array([method_inputs(bout, pair, bout.winner) for bout, pair in training])
    scale = StandardScaler().fit(inputs)
    classifier = LogisticRegression(C=.035, max_iter=1500)
    classifier.fit(scale.transform(inputs), [outcome(bout) for bout, _ in training])
    weights = classifier.coef_ / scale.scale_
    offsets = classifier.intercept_ - weights @ scale.mean_
    fitted = {"type": "fitted", "labels": labels, "weights": weights.tolist(),
              "offsets": offsets.tolist()}
    calibration_loss = conditional_loss(fitted, validation)
    baseline_loss = conditional_loss(baseline, validation)
    selected = fitted if calibration_loss < baseline_loss else baseline
    return selected, baseline, {"fitted": calibration_loss, "division": baseline_loss}


def train_snapshot(directory, output):
    if not (directory / IDENTITIES).is_file():
        raise FileNotFoundError(f"Missing {IDENTITIES}: run training with --fetch or supply the identity snapshot")
    bouts, fighters, coverage = read_snapshot(directory)
    examples, states = timed_history(bouts, fighters)
    decisive = [(bout, pair) for bout, pair in examples if bout.division and bout.method in LABELS]
    train = [(bout, pair) for bout, pair in decisive if bout.day < TRAIN_END]
    calibration = [(bout, pair) for bout, pair in decisive if TRAIN_END <= bout.day < TEST_START]
    test = [(bout, pair) for bout, pair in decisive if bout.day >= TEST_START]
    backtest_winners = {year: annual_coefficients(decisive, year)
                        for year in sorted({bout.day.year for bout, _ in test})}
    cutoff = bouts[-1].day
    coefficients = annual_coefficients(decisive, cutoff.year + 1)
    labels = np.array([bout.winner == 0 for bout, _ in test], dtype=int)
    test_inputs = winner_inputs(test)
    predictions = expit(np.array([np.dot(inputs, backtest_winners[bout.day.year])
                                  for inputs, (bout, _) in zip(test_inputs, test)]))
    elo = 1 / (1 + 10 ** (-test_inputs[:, 0] / 4))
    metrics = {
        "trainingBouts": len(train), "calibrationBouts": len(calibration),
        "testBouts": len(test), "testFrom": test[0][0].day.isoformat(),
        "testThrough": test[-1][0].day.isoformat(),
        "winnerProcedure": "annual_refit",
        "winner": winner_metrics(labels, predictions),
        "elo": winner_metrics(labels, elo),
        "coinFlip": {"logLoss": float(np.log(2)), "brier": .25},
        "methodRound": {},
    }
    method = {}
    for rounds in (3, 5):
        selected, baseline, validation = method_model(train, calibration, rounds)
        test_period = [(bout, pair) for bout, pair in test if bout.scheduled == rounds]
        metrics["methodRound"][str(rounds)] = {
            "model": selected["type"], "testBouts": len(test_period),
            "logLoss": conditional_loss(selected, test_period),
            "divisionLogLoss": conditional_loss(baseline, test_period),
            "calibrationLogLoss": validation,
        }
        method[str(rounds)] = selected

    # Latest available snapshot defines the display roster. Historical scores above
    # were produced before updating either fighter with the scored bout.
    snapshot = date.fromordinal(cutoff.toordinal() + 1)
    roster = []
    for key, state in sorted(states.items(), key=lambda item: item[1].display_name.casefold()):
        if key.startswith("unresolved:") or state.division is None or (cutoff - state.last).days > 730:
            continue
        athlete = fighters[key]
        roster.append({
            "id": athlete.source_id or key,
            "name": state.display_name,
            "division": state.division,
            "bouts": state.fights,
            "lastFight": state.last.isoformat(),
            "knownAge": athlete.birth is not None and 18 <= (snapshot - athlete.birth).days / 365.2425 <= 60,
            "features": [round(value, 6) for value in state.vector(snapshot, state.division, athlete)],
        })
    payload = {
        "version": 2,
        "asOf": cutoff.isoformat(),
        "sourceCommit": SOURCE_COMMIT,
        "coverage": coverage,
        "divisions": [{"id": key, "name": name, "limit": limit} for key, name, limit in DIVISIONS],
        "interactions": INTERACTIONS,
        "winner": coefficients.tolist(),
        "backtestWinners": {str(year): weights.tolist() for year, weights in backtest_winners.items()},
        "method": method,
        "roster": roster,
        "backtest": metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps(metrics, indent=2))
    print(f"Exported {len(roster)} athletes across {len(set(f['division'] for f in roster))} divisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data/ufcstats"))
    parser.add_argument("--output", type=Path, default=Path("public/model.json"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.data)
    train_snapshot(args.data, args.output)
