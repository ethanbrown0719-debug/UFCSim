"""Cross-check historical outcomes and statistics against the second UFCStats mirror."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ufc_data import IDENTITIES, clock, name_key, read_snapshot, rows, stats_row

# Published stat copies disagree on these fields. Keep the pinned primary
# figures and record both sources' values so a new discrepancy stays visible.
REVIEWED_STATS = {
    "bef4df43d6052a02": ("control", (570, 11), (15, 569)),
    "23eec2d9cb2d78cd": ("takedownAttempts", (0, 0), (1, 0)),
}


def crosswalk_stats(row, last_round):
    try:
        sides = []
        for side in (1, 2):
            rounds = []
            for number in range(1, last_round + 1):
                prefix = f"p{side}_rd{number}_"
                rounds.append(stats_row({
                    "SIG.STR.": row[prefix + "Sig_str"],
                    "TD": row[prefix + "Td"],
                    "KD": row[prefix + "KD"],
                    "SUB.ATT": row[prefix + "Sub_att"],
                    "CTRL": row[prefix + "Ctrl"],
                }))
            sides.append(tuple(map(sum, zip(*rounds))))
        return tuple(sides)
    except (TypeError, ValueError):
        return None


def crosswalk_method(row):
    method = row["method"]
    if row["result"] == "D":
        return "draw"
    if method.startswith("Decision"):
        return "decision"
    if method.startswith(("KO/TKO", "TKO")):
        return "ko"
    if method == "Submission":
        return "submission"
    return "other"


def audit(directory):
    bouts, _, _ = read_snapshot(directory)
    external = defaultdict(list)
    for row in rows(directory, IDENTITIES):
        day = datetime.strptime(row["event_date"], "%B %d, %Y").date()
        names = tuple(name_key(row[field]) for field in ("player1", "player2"))
        external[day, *sorted(names)].append((names, row))

    counts = Counter()
    discrepancies = []
    reviewed = []
    for bout in bouts:
        names = tuple(map(name_key, bout.source_names))
        matches = external[bout.day, *sorted(names)]
        if len(matches) != 1:
            counts["ambiguous" if matches else "unmatched"] += 1
            continue
        other_names, row = matches[0]
        reversed_order = other_names != names
        winner = {"W": 0, "L": 1, "D": None}[row["result"]]
        if reversed_order and winner is not None:
            winner = 1 - winner
        counts["resultsCompared"] += 1
        seconds = (int(row["round"]) - 1) * 300 + clock(row["time"])
        if (winner, crosswalk_method(row), int(row["round"]), seconds) != (
            bout.winner, bout.method, bout.end_round, bout.seconds
        ):
            discrepancies.append({"bout": bout.id, "kind": "result"})
        stats = crosswalk_stats(row, bout.end_round)
        if stats is None or bout.stats is None:
            counts["statsUnavailable"] += 1
            continue
        counts["statsCompared"] += 1
        aligned = stats[::-1] if reversed_order else stats
        fields = ("strikes", "strikeAttempts", "takedowns", "takedownAttempts",
                  "knockdowns", "submissionAttempts", "control")
        small_control_delta = False
        for name, primary, comparison in zip(fields, zip(*bout.stats), zip(*aligned)):
            if primary == comparison:
                continue
            # The two mirrors differ by small clock offsets accumulated over rounds.
            if name == "control":
                delta = max(abs(a - b) for a, b in zip(primary, comparison))
                if delta <= 6:
                    small_control_delta = True
                    counts["maxSmallControlDifferenceSeconds"] = max(
                        counts["maxSmallControlDifferenceSeconds"], delta
                    )
                    continue
            record = {"bout": bout.id, "field": name, "primary": primary, "comparison": comparison}
            if REVIEWED_STATS.get(bout.id) == (name, primary, comparison):
                reviewed.append(record)
            else:
                discrepancies.append(record)
        counts["smallControlClockDifferences"] += small_control_delta
    return {"modeledBouts": len(bouts), **counts, "reviewedStatDifferences": reviewed,
            "discrepancies": discrepancies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".data/ufcstats"))
    args = parser.parse_args()
    report = audit(args.data)
    print(json.dumps(report, indent=2))
    if report["discrepancies"]:
        raise SystemExit(1)
