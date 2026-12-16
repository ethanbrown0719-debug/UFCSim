"""Read a pinned UFCStats mirror or an equivalent local CSV snapshot."""

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from urllib.request import urlopen


SOURCE_COMMIT = "32a944381ee622963a979cc40fa6a9c12d401f4e"
SOURCE = f"https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/{SOURCE_COMMIT}"
FILES = (
    "ufc_event_details.csv",
    "ufc_fight_results.csv",
    "ufc_fight_stats.csv",
    "ufc_fighter_tott.csv",
)
DIVISIONS = (
    ("men-flyweight", "Flyweight", 125),
    ("men-bantamweight", "Bantamweight", 135),
    ("men-featherweight", "Featherweight", 145),
    ("men-lightweight", "Lightweight", 155),
    ("men-welterweight", "Welterweight", 170),
    ("men-middleweight", "Middleweight", 185),
    ("men-light-heavyweight", "Light Heavyweight", 205),
    ("men-heavyweight", "Heavyweight", 265),
    ("women-strawweight", "Women's Strawweight", 115),
    ("women-flyweight", "Women's Flyweight", 125),
    ("women-bantamweight", "Women's Bantamweight", 135),
    ("women-featherweight", "Women's Featherweight", 145),
)
CLASS_NAMES = sorted(DIVISIONS, key=lambda item: len(item[1]), reverse=True)
FORMATS = {"3 Rnd (5-5-5)": 3, "5 Rnd (5-5-5-5-5)": 5}


@dataclass(frozen=True)
class Fighter:
    name: str
    source_id: str | None
    birth: date | None


@dataclass(frozen=True)
class Bout:
    day: date
    id: str
    division: str
    names: tuple[str, str]
    scheduled: int
    end_round: int
    seconds: int
    winner: int | None
    method: str
    stats: tuple[tuple[int, ...], tuple[int, ...]] | None


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        path = directory / filename
        if path.exists():
            continue
        with urlopen(f"{SOURCE}/{filename}", timeout=30) as response:
            content = response.read()
        if not content.startswith(b"EVENT," if filename != FILES[-1] else b"FIGHTER,"):
            raise ValueError(f"Unexpected CSV header in {filename}")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)


def rows(directory: Path, filename: str):
    with (directory / filename).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def name_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold())
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def division_id(label: str) -> str | None:
    for key, name, _ in CLASS_NAMES:
        if re.search(rf"\b{re.escape(name)}\s+(?:Tournament\s+)?(?:Title\s*)?Bout$", label):
            if name == "Heavyweight" and "Super Heavyweight" in label:
                return None
            return key
    return None


def clock(value: str) -> int:
    minute, second = map(int, value.split(":"))
    if minute < 0 or not 0 <= second < 60:
        raise ValueError("Invalid clock")
    return minute * 60 + second


def stats_row(row: dict[str, str]) -> tuple[int, ...]:
    strikes = tuple(map(int, row["SIG.STR."].split(" of ")))
    takedowns = tuple(map(int, row["TD"].split(" of ")))
    if len(strikes) != 2 or len(takedowns) != 2:
        raise ValueError("Incomplete stats")
    counts = tuple(float(row[field]) for field in ("KD", "SUB.ATT"))
    if not all(value.is_integer() for value in counts):
        raise ValueError("Invalid count")
    values = (*strikes, *takedowns, *map(int, counts), clock(row["CTRL"]))
    if min(values) < 0 or strikes[0] > strikes[1] or takedowns[0] > takedowns[1]:
        raise ValueError("Invalid stats")
    return values


def aggregate_stats(rounds, keys, last_round):
    schedule = range(1, last_round + 1)
    if set(rounds) != {(fighter, number) for fighter in keys for number in schedule}:
        return None
    sides = [[rounds[fighter, number] for number in schedule] for fighter in keys]
    return tuple(tuple(map(sum, zip(*side))) for side in sides)


def read_snapshot(directory: Path):
    report = Counter()
    events = {}
    for row in rows(directory, FILES[0]):
        day = datetime.strptime(row["DATE"], "%B %d, %Y").date()
        event = row["EVENT"].strip()
        if event in events:
            raise ValueError(f"Ambiguous event name {row['EVENT']}")
        events[event] = day

    matches = defaultdict(set)
    for row in rows(directory, FILES[3]):
        name = row["FIGHTER"].strip()
        source_id = row["URL"].rstrip("/").rsplit("/", 1)[-1]
        try:
            birth = datetime.strptime(row["DOB"].strip(), "%b %d, %Y").date()
        except ValueError:
            birth = None
        matches[name_key(name)].add(Fighter(name, source_id, birth))
    fighters = {key: next(iter(values)) for key, values in matches.items() if len(values) == 1}
    ambiguous = set(matches) - set(fighters)

    all_stats = defaultdict(dict)
    ambiguous_stats = set()
    for row in rows(directory, FILES[2]):
        bout_key = (row["EVENT"].strip(), row["BOUT"].strip())
        try:
            round_key = (name_key(row["FIGHTER"]), int(row["ROUND"].removeprefix("Round ")))
            value = stats_row(row)
        except (ValueError, TypeError):
            ambiguous_stats.add(bout_key)
            continue
        if round_key in all_stats[bout_key] and all_stats[bout_key][round_key] != value:
            ambiguous_stats.add(bout_key)
        all_stats[bout_key][round_key] = value

    results = list(rows(directory, FILES[1]))
    bout_keys = Counter((row["EVENT"].strip(), row["BOUT"].strip()) for row in results)
    ids = Counter(row["URL"].rstrip("/").rsplit("/", 1)[-1] for row in results)
    bouts = []
    for row in results:
        report["sourceBouts"] += 1
        key = (row["EVENT"].strip(), row["BOUT"].strip())
        bout_id = row["URL"].rstrip("/").rsplit("/", 1)[-1]
        division = division_id(row["WEIGHTCLASS"].strip())
        scheduled = FORMATS.get(row["TIME FORMAT"].strip())
        if not division or not scheduled or key[0] not in events:
            report["outsideModelFormat"] += 1
            continue
        names = tuple(key[1].split(" vs. "))
        fighter_keys = tuple(map(name_key, names))
        if (
            len(fighter_keys) != 2
            or len(set(fighter_keys)) != 2
            or ambiguous.intersection(fighter_keys)
            or bout_keys[key] != 1
            or ids[bout_id] != 1
        ):
            report["ambiguousBouts"] += 1
            continue
        outcome = row["OUTCOME"].strip()
        if outcome == "NC/NC":
            report["noContests"] += 1
            continue
        if outcome not in {"W/L", "L/W", "D/D"}:
            raise ValueError(f"Unsupported result {outcome}: {bout_id}")
        winner = {"W/L": 0, "L/W": 1, "D/D": None}[outcome]
        method = row["METHOD"].strip()
        if winner is None:
            method = "draw"
        elif method.startswith("Decision"):
            method = "decision"
        elif method.startswith(("KO/TKO", "TKO")):
            method = "ko"
        elif method == "Submission":
            method = "submission"
        else:
            method = "other"
        end_round = int(row["ROUND"])
        end_clock = clock(row["TIME"])
        if not 1 <= end_round <= scheduled or end_clock > 300:
            report["invalidTiming"] += 1
            continue
        seconds = (end_round - 1) * 300 + end_clock
        stats = None if key in ambiguous_stats else aggregate_stats(
            all_stats.get(key, {}), fighter_keys, end_round
        )
        if stats is None:
            report["missingStats"] += 1
        bouts.append(Bout(events[key[0]], bout_id, division, fighter_keys, scheduled,
                          end_round, seconds, winner, method, stats))
        for name, fighter_key in zip(names, fighter_keys):
            fighters.setdefault(fighter_key, Fighter(name.strip(), None, None))
    report["modeledBouts"] = len(bouts)
    return sorted(bouts, key=lambda fight: (fight.day, fight.id)), fighters, dict(report)
