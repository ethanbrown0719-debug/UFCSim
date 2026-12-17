"""Score the frozen model against matched historical market probabilities."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.special import expit

from features import advantages, timed_history
from train import LABELS, TEST_START, winner_metrics
from ufc_data import IDENTITIES, name_key, read_snapshot, snapshot_hashes


SOURCE = "shortlikeafox/ultimate_ufc_dataset"
COMMIT = "31d2941509506c9f20e02a5f1de9c253c5289f9c"
CHECKSUM = "b8aa6604539d5981bba561cb65da26133567732145ca48efbec2d9423b081937"


def read_market(path):
    quotes = defaultdict(list)
    rejected = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = date.fromisoformat(row["date"])
            if day < TEST_START or row["Winner"] not in {"Red", "Blue"}:
                continue
            try:
                red, blue = (float(row[key]) for key in ("R_odds", "B_odds"))
            except (ValueError, TypeError):
                rejected["invalidPrices"] += 1
                continue
            if not all(np.isfinite(odd) and abs(odd) >= 100 for odd in (red, blue)):
                rejected["invalidPrices"] += 1
                continue
            raw = [100 / (odd + 100) if odd > 0 else -odd / (100 - odd) for odd in (red, blue)]
            a, b = (name_key(row[key]) for key in ("R_fighter", "B_fighter"))
            probability = raw[0] / sum(raw)
            red_won = row["Winner"] == "Red"
            if a > b:
                a, b, probability, red_won = b, a, 1 - probability, not red_won
            quotes[day, a, b].append((probability, red_won))
    rejected["duplicateQuoteRows"] = sum(len(values) for values in quotes.values() if len(values) > 1)
    return {key: values[0] for key, values in quotes.items() if len(values) == 1}, rejected


def loss(label, probability):
    return -np.log(probability if label else 1 - probability)


def paired_interval(day_errors):
    """Resample complete dates to preserve correlation within each event date."""
    groups = np.array([(sum(values), len(values)) for values in day_errors.values()])
    rng = np.random.default_rng(20261216)
    sample = groups[rng.integers(0, len(groups), size=(5000, len(groups)))].sum(axis=1)
    return np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist()


def compare(data, artifact, market):
    if not (data / IDENTITIES).is_file():
        raise FileNotFoundError(f"Missing {IDENTITIES}: run training with --fetch before benchmarking")
    payload = json.loads(artifact.read_text())
    if payload.get("sourceHashes") != snapshot_hashes(data):
        raise ValueError("Model and historical benchmark use different source files. Rebuild the model.")
    quotes, rejected = read_market(market)
    bouts, fighters, _ = read_snapshot(data)
    examples, _ = timed_history(bouts, fighters)
    coefficients = {int(year): np.asarray(weights) for year, weights in payload["backtestWinners"].items()}
    labels, model, public = [], [], []
    day_errors = defaultdict(list)
    for bout, pair in examples:
        if bout.day < TEST_START:
            continue
        a, b = map(name_key, bout.source_names)
        flipped = a > b
        quote = quotes.pop((bout.day, *sorted((a, b))), None)
        if not quote:
            continue
        if not bout.division or bout.method not in LABELS:
            rejected["outsideModelOutcome"] += 1
            continue
        market_probability, first_won = quote
        label = int(bout.winner == 0)
        if flipped:
            market_probability, first_won = 1 - market_probability, not first_won
        if label != first_won:
            rejected["resultDisagreement"] += 1
            continue
        estimate = float(expit(np.dot(advantages(*pair), coefficients[bout.day.year])))
        labels.append(label)
        model.append(estimate)
        public.append(market_probability)
        day_errors[bout.day].append(loss(label, estimate) - loss(label, market_probability))
    if not labels:
        raise ValueError("No compatible matched market observations")
    return {
        "source": SOURCE,
        "sourceCommit": COMMIT,
        "marketQuoteTiming": "unknown",
        "matchedBouts": len(labels),
        "unmatchedQuoteKeys": len(quotes),
        "excludedQuoteRows": dict(rejected),
        "from": min(day_errors).isoformat(),
        "through": max(day_errors).isoformat(),
        "model": winner_metrics(np.asarray(labels), np.asarray(model)),
        "market": winner_metrics(np.asarray(labels), np.asarray(public)),
        "modelMinusMarketLogLoss95PercentCI": paired_interval(day_errors),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data/ufcstats"))
    parser.add_argument("--model", type=Path, default=Path("public/model.json"))
    parser.add_argument("--market", type=Path, default=Path(".data/validation/market.csv"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        if not args.market.exists():
            url = f"https://raw.githubusercontent.com/{SOURCE}/{COMMIT}/ufc-master.csv"
            with urlopen(url, timeout=30) as response:
                content = response.read()
            if sha256(content).hexdigest() != CHECKSUM:
                raise ValueError("Market snapshot checksum mismatch")
            args.market.parent.mkdir(parents=True, exist_ok=True)
            args.market.write_bytes(content)
        if sha256(args.market.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError("Market snapshot checksum mismatch")
    print(json.dumps(compare(args.data, args.model, args.market), indent=2, allow_nan=False))
