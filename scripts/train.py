"""Fit and backtest a portable UFC matchup model."""

import argparse
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from evaluation import binary_losses, paired_interval
from features import INTERACTIONS, advantages, timed_history
from ufc_data import DIVISIONS, IDENTITIES, SOURCE_COMMIT, fetch, read_snapshot, snapshot_hashes


TRAIN_END = date(2024, 1, 1)
TEST_START = date(2025, 1, 1)
LABELS = ("decision", "ko", "submission")
CLASS_INDEX = {key: i for i, (key, _, _) in enumerate(DIVISIONS)}
HISTORICAL_PROTOCOL = "annual_prior_identity_no_profiles"


def historical_examples(directory, year):
    cutoff = date(year, 1, 1)
    bouts, fighters, _ = read_snapshot(directory, historical_before=cutoff)
    return timed_history([bout for bout in bouts if bout.day.year <= year], fighters)[0]


def eligible_examples(examples):
    return [(bout, pair) for bout, pair in examples if bout.division and bout.method in LABELS]


def outcome(bout):
    return bout.method if bout.method == "decision" else f"{bout.method}-{bout.end_round}"


def winner_inputs(examples):
    return np.array([advantages(*pair) for _, pair in examples])


def method_inputs(bout, pair, side):
    first, second = pair[side], pair[1 - side]
    divisions = [float(i == CLASS_INDEX[bout.division]) for i in range(len(DIVISIONS))]
    return [*first, *second, *advantages(first, second), *divisions]


def accuracy(labels, probabilities):
    probabilities = np.asarray(probabilities)
    correct = (np.asarray(labels) == (probabilities > .5)).astype(float)
    correct[probabilities == .5] = .5
    return float(correct.mean())


def winner_metrics(labels, probabilities):
    return {
        "logLoss": log_loss(labels, probabilities, labels=[0, 1]),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "accuracy": accuracy(labels, probabilities),
        "auc": roc_auc_score(labels, probabilities),
    }


def fit_winner_weights(examples, end, regularization, decay_days):
    x = winner_inputs(examples)
    y = np.array([fight.winner == 0 for fight, _ in examples], dtype=int)
    weight = np.ones(len(examples)) if decay_days is None else np.exp(
        -np.array([(end - bout.day).days for bout, _ in examples]) / decay_days
    )
    weight = np.tile(weight, 2)
    mirrored = np.vstack((x, -x))
    scale = StandardScaler(with_mean=False).fit(mirrored, sample_weight=weight)
    regression = LogisticRegression(C=regularization, fit_intercept=False, max_iter=1500)
    regression.fit(scale.transform(mirrored), np.concatenate((y, 1 - y)), sample_weight=weight)
    return regression.coef_[0] / scale.scale_


def winner_model(train, calibration, end, regularization, decay_days):
    scores = winner_inputs(calibration) @ fit_winner_weights(train, end, regularization, decay_days)
    expected = np.array([fight.winner == 0 for fight, _ in calibration], dtype=int)
    scalar = minimize_scalar(lambda factor: log_loss(expected, expit(scores * factor)),
                             bounds=(0.25, 2), method="bounded").x
    return fit_winner_weights(train + calibration, end, regularization, decay_days) * scalar


def refit_coefficients(examples, end, *, regularization=.01, decay_days=2500):
    start = end - timedelta(days=365)
    prior = [(bout, pair) for bout, pair in examples if bout.day < start]
    calibration = [(bout, pair) for bout, pair in examples if start <= bout.day < end]
    return winner_model(prior, calibration, end, regularization, decay_days)


def annual_coefficients(examples, year):
    return refit_coefficients(examples, date(year, 1, 1))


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
    fitted = weight / weight.sum(axis=1, keepdims=True)
    if model["type"] == "blend":
        priors = np.array([model["division"][bout.division] for bout, _ in examples])
        return model["share"] * fitted + (1 - model["share"]) * priors
    return fitted


def conditional_losses(predictor, examples):
    prob = method_probabilities(predictor, examples)
    indices = {label: i for i, label in enumerate(predictor["labels"])}
    actual = [indices[outcome(bout)] for bout, _ in examples]
    return -np.log(prob[np.arange(len(examples)), actual])


def method_model(train, rounds, *, regularization=.003, share=.75):
    training = [(bout, pair) for bout, pair in train if bout.scheduled == rounds]
    labels = np.unique([outcome(bout) for bout, _ in training]).tolist()
    baseline = {"type": "division", "labels": labels, "division": conditional_baseline(training, labels)}
    inputs = np.array([method_inputs(bout, pair, bout.winner) for bout, pair in training])
    scale = StandardScaler().fit(inputs)
    classifier = LogisticRegression(C=regularization, max_iter=1500)
    classifier.fit(scale.transform(inputs), [outcome(bout) for bout, _ in training])
    weights = classifier.coef_ / scale.scale_
    offsets = classifier.intercept_ - weights @ scale.mean_
    fitted = {"type": "blend" if share < 1 else "fitted", "labels": labels,
              "weights": weights.tolist(), "offsets": offsets.tolist()}
    if share < 1:
        fitted.update(share=share, division=baseline["division"])
    return fitted, baseline


def score_methods(folds, rounds):
    first = folds[min(folds)]
    training = [(bout, pair) for bout, pair in first if bout.day < TRAIN_END]
    calibration = [(bout, pair) for bout, pair in first if TRAIN_END <= bout.day < TEST_START]
    legacy_fit, legacy_base = method_model(training, rounds, regularization=.035, share=1)
    validation = [(bout, pair) for bout, pair in calibration if bout.scheduled == rounds]
    legacy = min((legacy_fit, legacy_base), key=lambda model: conditional_losses(model, validation).mean())
    scores = []
    for year, examples in folds.items():
        previous = [(bout, pair) for bout, pair in examples if bout.day.year < year]
        period = [(bout, pair) for bout, pair in examples if bout.day.year == year and bout.scheduled == rounds]
        if period:
            model, prior = method_model(previous, rounds)
            scores.append((period, conditional_losses(model, period), conditional_losses(prior, period),
                           conditional_losses(legacy, period)))
    return scores


def train_snapshot(directory, output):
    if not (directory / IDENTITIES).is_file():
        raise FileNotFoundError(f"Missing {IDENTITIES}: run training with --fetch or supply the identity snapshot")
    bouts, fighters, coverage = read_snapshot(directory)
    examples, states = timed_history(bouts, fighters)
    decisive = eligible_examples(examples)
    years = sorted({bout.day.year for bout, _ in decisive if bout.day >= TEST_START})
    folds = {year: eligible_examples(historical_examples(directory, year)) for year in years}
    test = [(bout, pair) for year, fold in folds.items() for bout, pair in fold
            if bout.day.year == year]
    backtest_winners = {year: annual_coefficients(fold, year) for year, fold in folds.items()}
    cutoff = bouts[-1].day
    snapshot = cutoff + timedelta(days=1)
    coefficients = refit_coefficients(decisive, snapshot)
    labels = np.array([bout.winner == 0 for bout, _ in test], dtype=int)
    test_inputs = winner_inputs(test)
    predictions = expit(np.array([np.dot(inputs, backtest_winners[bout.day.year])
                                  for inputs, (bout, _) in zip(test_inputs, test)]))
    prior_winners = {
        year: refit_coefficients(
            fold, date(year, 1, 1), regularization=.12, decay_days=None
        ) for year, fold in folds.items()
    }
    prior_predictions = expit([np.dot(inputs, prior_winners[bout.day.year])
                               for inputs, (bout, _) in zip(test_inputs, test)])
    elo = 1 / (1 + 10 ** (-test_inputs[:, 0] / 4))
    metrics = {
        "testBouts": len(test), "testFrom": test[0][0].day.isoformat(),
        "testThrough": test[-1][0].day.isoformat(),
        "winnerProcedure": HISTORICAL_PROTOCOL,
        "winner": winner_metrics(labels, predictions),
        "previousWinnerFit": winner_metrics(labels, prior_predictions),
        "winnerFitLogLossDelta95PercentCI": paired_interval(
            [bout.day for bout, _ in test],
            binary_losses(labels, predictions) - binary_losses(labels, prior_predictions),
        ),
        "elo": winner_metrics(labels, elo),
        "coinFlip": {"logLoss": float(np.log(2)), "brier": .25},
        "methodRound": {},
    }
    joint_losses = []
    legacy_joint_losses = []
    joint_dates = []
    method = {}
    for rounds in (3, 5):
        scores = score_methods(folds, rounds)
        selected = np.concatenate([score[1] for score in scores])
        division = np.concatenate([score[2] for score in scores])
        legacy = np.concatenate([score[3] for score in scores])
        period = [row for score in scores for row in score[0]]
        p = expit([np.dot(advantages(*pair), backtest_winners[bout.day.year]) for bout, pair in period])
        winner_losses = binary_losses([bout.winner == 0 for bout, _ in period], p)
        days = [bout.day for bout, _ in period]
        joint_dates.extend(days)
        joint_losses.extend(winner_losses + selected)
        legacy_joint_losses.extend(winner_losses + legacy)
        metrics["methodRound"][str(rounds)] = {
            "model": "blend", "testBouts": len(selected),
            "logLoss": float(selected.mean()), "divisionLogLoss": float(division.mean()),
            "previousLogLoss": float(legacy.mean()),
            "logLossDelta95PercentCI": paired_interval(days, selected - legacy),
        }
        method[str(rounds)] = method_model(decisive, rounds)[0]
    metrics["jointLogLoss"] = float(np.mean(joint_losses))
    metrics["previousMethodJointLogLoss"] = float(np.mean(legacy_joint_losses))
    metrics["methodJointLogLossDelta95PercentCI"] = paired_interval(
        joint_dates, np.asarray(joint_losses) - legacy_joint_losses
    )

    # Latest available snapshot defines the display roster. Historical scores above
    # were produced before updating either fighter with the scored bout.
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
        "version": 4,
        "asOf": cutoff.isoformat(),
        "sourceCommit": SOURCE_COMMIT,
        "sourceHashes": snapshot_hashes(directory),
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
