"""Read a pinned UFCStats mirror or an equivalent local CSV snapshot."""

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


SOURCE_COMMIT = "32a944381ee622963a979cc40fa6a9c12d401f4e"
SOURCE = f"https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/{SOURCE_COMMIT}"
IDENTITY_COMMIT = "ddb426b4d34a048a1d452aa775e46fe82fea8720"
IDENTITY_URL = (
    "https://raw.githubusercontent.com/DanMcInerney/mma-ai/"
    f"{IDENTITY_COMMIT}/data/raw/ufcstats/competitions.csv"
)
IDENTITIES = "competitions.csv"
FILES = (
    "ufc_event_details.csv",
    "ufc_fight_results.csv",
    "ufc_fight_stats.csv",
    "ufc_fighter_tott.csv",
)
CHECKSUMS = {
    FILES[0]: "26f83e0199b52aaa3c3b2ee2fc48b001c03518d5bbed4cb8b8bb3f59755f5b5e",
    FILES[1]: "c6c09dc847d34088dfad8d764be534463b1cd25bfacdf1a7841b40a7613befba",
    FILES[2]: "78f88dd2fb475884c442d0135ad3d05e4d570caa47c3c2b3ba0205e00c9c7073",
    FILES[3]: "d8d0a75556a86a18b236916fc67bb581385f7c72361ac3e83ade6a121c362fdc",
    IDENTITIES: "22543d9b6863221073f32e900138e7c6f4f10716fe8bb86f4fd026af5040b1e0",
}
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
# Cards newer than the identity snapshot, verified against UFC athlete profiles.
VERIFIED_IDENTITIES = {
    ("c9ebf0a49e7c2d75", "bruno silva"): "294aa73dbf37d281",
    ("034c04e480d87b8f", "jean silva"): "52ef95b5860fb28c",
    ("041f9b7dd3542fa6", "anthony romero"): "4419acb81e6f0ea4",
}
# The identity feed links Fortune's two bouts to a profile with Malpica's name
# and date of birth. Preserve his fight history without inheriting that profile.
PROFILE_CONFLICTS = {
    ("bc7f4b2d4c2724a2", "tyrell fortune"): "name:tyrell fortune",
    # https://www.ufc.com/athlete/jose-montanha-da-silva
    ("1f8cd7634e8286ff", "jose montanha"): "4e30f2761b6bd3b5",
}


@dataclass(frozen=True)
class Fighter:
    name: str
    source_id: str | None
    birth: date | None


PROFILE_OVERRIDES = {
    # https://www.sherdog.com/fighter/Tyrell-Fortune-204623
    "name:tyrell fortune": Fighter("Tyrell Fortune", None, date(1990, 7, 4)),
}


@dataclass(frozen=True)
class Bout:
    day: date
    id: str
    division: str | None
    names: tuple[str, str]
    scheduled: int
    end_round: int
    seconds: int
    winner: int | None
    method: str
    stats: tuple[tuple[int, ...], tuple[int, ...]] | None
    source_names: tuple[str, str]


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in CHECKSUMS.items():
        path = directory / filename
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Cached {filename} does not match the pinned snapshot")
            continue
        url = IDENTITY_URL if filename == IDENTITIES else f"{SOURCE}/{filename}"
        with urlopen(url, timeout=30) as response:
            content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {filename}")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)


def rows(directory: Path, filename: str):
    with (directory / filename).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def snapshot_hashes(directory: Path) -> dict[str, str]:
    return {filename: sha256((directory / filename).read_bytes()).hexdigest()
            for filename in (*FILES, IDENTITIES)}


def name_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold())
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def source_id(url: str) -> str:
    return url.strip().rstrip("/").rsplit("/", 1)[-1]


def identity_links(directory, before=None):
    links = defaultdict(set)
    if not (directory / IDENTITIES).exists():
        return links
    for row in rows(directory, IDENTITIES):
        if before is not None and datetime.strptime(row["event_date"], "%B %d, %Y").date() >= before:
            continue
        names = tuple(name_key(row[f"player{i}"]) for i in (1, 2))
        ids = tuple(source_id(row[f"player{i}_url"]) for i in (1, 2))
        if before is None:
            ids = tuple(PROFILE_CONFLICTS.get((athlete_id, name), athlete_id)
                        for athlete_id, name in zip(ids, names))
        if all(names) and all(ids) and len(set(names)) == len(set(ids)) == 2:
            links[source_id(row["event_url"]), names].add(ids)
            links[source_id(row["event_url"]), names[::-1]].add(ids[::-1])
    return links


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


def read_snapshot(directory: Path, *, historical_before: date | None = None):
    """Use the dated bout crosswalk alone when loading a historical fold."""
    report = Counter()
    events = {}
    for row in rows(directory, FILES[0]):
        day = datetime.strptime(row["DATE"], "%B %d, %Y").date()
        event = row["EVENT"].strip()
        if event in events:
            raise ValueError(f"Ambiguous event name {row['EVENT']}")
        events[event] = (day, source_id(row["URL"]))

    matches = defaultdict(set)
    profile_rows = rows(directory, FILES[3]) if historical_before is None else ()
    for row in profile_rows:
        name = row["FIGHTER"].strip()
        profile_id = source_id(row["URL"])
        try:
            birth = datetime.strptime(row["DOB"].strip(), "%b %d, %Y").date()
        except ValueError:
            birth = None
        matches[name_key(name)].add(Fighter(name, profile_id, birth))
    profiles = {profile.source_id: profile for values in matches.values() for profile in values}
    if historical_before is None:
        profiles.update(PROFILE_OVERRIDES)
    links = identity_links(directory, historical_before)
    known = defaultdict(set, {
        name: {profile.source_id for profile in values} for name, values in matches.items()
    })
    for (_, names), candidates in links.items():
        if len(candidates) == 1:
            for name, athlete_id in zip(names, next(iter(candidates))):
                known[name].add(athlete_id)
    fighters = {}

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

    source_results = defaultdict(list)
    for row in rows(directory, FILES[1]):
        report["sourceBouts"] += 1
        source_results[source_id(row["URL"])].append(row)
    results = []
    for fight_id, candidates in source_results.items():
        dated = [row for row in candidates if row["EVENT"].strip() in events]
        if not fight_id or len(dated) != 1:
            report["unresolvedEventRows"] += len(candidates)
            continue
        report["duplicateURLRows"] += len(candidates) - 1
        results.append(dated[0])
    bout_keys = Counter((row["EVENT"].strip(), row["BOUT"].strip()) for row in results)
    bouts = []
    for row in results:
        key = (row["EVENT"].strip(), row["BOUT"].strip())
        bout_id = source_id(row["URL"])
        day, event_id = events[key[0]]
        division = division_id(row["WEIGHTCLASS"].strip())
        scheduled = FORMATS.get(row["TIME FORMAT"].strip())
        if not scheduled:
            report["outsideModelFormat"] += 1
            continue
        names = tuple(key[1].split(" vs. "))
        name_keys = tuple(map(name_key, names))
        ids = links.get((event_id, name_keys), set())
        if len(name_keys) != 2 or len(set(name_keys)) != 2 or bout_keys[key] != 1 or len(ids) > 1:
            report["ambiguousBouts"] += 1
            continue
        if ids:
            fighter_keys = next(iter(ids))
        else:
            fighter_keys = []
            for name in name_keys:
                verified = VERIFIED_IDENTITIES.get((bout_id, name)) if historical_before is None else None
                if verified in known[name]:
                    fighter_keys.append(verified)
                elif len(known[name]) == 1:
                    fighter_keys.append(next(iter(known[name])))
                elif known[name]:
                    report["unresolvedFighterSides"] += 1
                    fighter_keys.append(f"unresolved:{bout_id}:{name}")
                else:
                    fighter_keys.append(f"name:{name}")
            fighter_keys = tuple(fighter_keys)
        if len(set(fighter_keys)) != 2:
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
            all_stats.get(key, {}), name_keys, end_round
        )
        if stats is None:
            report["missingStats"] += 1
        if division is None:
            report["classlessHistoryBouts"] += 1
        bouts.append(Bout(day, bout_id, division, fighter_keys, scheduled,
                          end_round, seconds, winner, method, stats, names))
        for name, fighter_key in zip(names, fighter_keys):
            profile = profiles.get(fighter_key, Fighter(name.strip(), None, None))
            fighters.setdefault(fighter_key, profile)
    report["modeledBouts"] = len(bouts)
    return sorted(bouts, key=lambda fight: (fight.day, fight.id)), fighters, dict(report)
