"""Build fight features using strictly earlier event dates."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import groupby
from math import exp, log1p

from ufc_data import Bout, Fighter


def elo_probability(difference: float) -> float:
    return 1 / (1 + 10 ** (-difference / 400))


@dataclass
class History:
    last: date | None = None
    division: str | None = None
    display_name: str | None = None
    fights: int = 0
    division_fights: dict = field(default_factory=lambda: defaultdict(int))
    elo: float = 1500
    recent: list = field(default_factory=list)

    def vector(self, day: date, division: str | None, fighter: Fighter) -> list[float]:
        age = (day - fighter.birth).days / 365.2425 if fighter.birth else 30
        if not 18 <= age <= 60:
            age = 30
        layoff = (day - self.last).days if self.last else 365
        # UFC priors keep estimates finite and moderate after short fights.
        minutes = 35.0
        landed, attempts, absorbed, faced = 126.0, 280.0, 126.0, 280.0
        td, td_attempts, td_against, td_faced = 3.5, 9.0, 3.5, 9.0
        kd, kd_against, sub, sub_against, control, controlled = (.8, .8, 1.4, 1.4, 210, 210)
        win_weight, total_weight, opposition = 2.0, 4.0, 6000.0
        ko_wins, sub_wins = .7, .45
        for bout, side, opponent_elo in self.recent:
            weight = exp(-(day - bout.day).days / 1000) * (1 if bout.division == division else .65)
            total_weight += weight
            win_weight += weight * (0.5 if bout.winner is None else (bout.winner == side))
            opposition += weight * opponent_elo
            if bout.winner == side:
                ko_wins += weight * (bout.method == "ko")
                sub_wins += weight * (bout.method == "submission")
            if bout.stats is None or bout.seconds < 1:
                continue
            own, other = bout.stats[side], bout.stats[1 - side]
            minutes += weight * bout.seconds / 60
            landed += weight * own[0]
            attempts += weight * own[1]
            absorbed += weight * other[0]
            faced += weight * other[1]
            td += weight * own[2]
            td_attempts += weight * own[3]
            td_against += weight * other[2]
            td_faced += weight * other[3]
            kd += weight * own[4]
            kd_against += weight * other[4]
            sub += weight * own[5]
            sub_against += weight * other[5]
            control += weight * own[6]
            controlled += weight * other[6]
        return [
            (self.elo - 1500) / 100,
            (opposition / total_weight - 1500) / 100,
            log1p(self.fights),
            log1p(self.division_fights.get(division, 0)),
            (age - 30) / 10,
            max(age - 31, 0) / 10,
            log1p(min(layoff, 1460) / 90),
            win_weight / total_weight,
            landed / minutes, absorbed / minutes,
            landed / attempts, absorbed / faced,
            td / minutes * 15, td_against / minutes * 15,
            td / td_attempts, td_against / td_faced,
            kd / minutes * 15, kd_against / minutes * 15,
            sub / minutes * 15, sub_against / minutes * 15,
            control / (minutes * 60), controlled / (minutes * 60),
            ko_wins / total_weight, sub_wins / total_weight,
        ]


# Each signed term reverses when the two fighter vectors are swapped.
INTERACTIONS = ((8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21))


def advantages(first, second):
    return [
        *(a - b for a, b in zip(first, second)),
        *(first[attack] * second[allowed] - second[attack] * first[allowed]
          for attack, allowed in INTERACTIONS),
    ]


def timed_history(bouts: list[Bout], fighters: dict[str, Fighter]):
    states = defaultdict(History)
    examples = []
    for _, date_bouts in groupby(bouts, key=lambda bout: bout.day):
        day = list(date_bouts)
        updates = []
        seen_by_date = defaultdict(set)
        for bout in day:
            red, blue = (states[name] for name in bout.names)
            context = tuple(states[name].vector(bout.day, bout.division, fighters[name])
                            for name in bout.names)
            examples.append((bout, context))
            expected = elo_probability(red.elo - blue.elo)
            actual = 0.5 if bout.winner is None else float(bout.winner == 0)
            delta = 34 * (actual - expected)
            updates.append((bout, 0, blue.elo, delta))
            updates.append((bout, 1, red.elo, -delta))
            if bout.division:
                for name in bout.names:
                    seen_by_date[name].add(bout.division)
        for bout, side, opponent_elo, delta in updates:
            name = bout.names[side]
            state = states[name]
            state.last = bout.day
            state.display_name = bout.source_names[side].strip()
            if bout.division and len(seen_by_date[name]) == 1:
                state.division = bout.division
            state.fights += 1
            if bout.division:
                state.division_fights[bout.division] += 1
            state.elo += delta
            state.recent.append((bout, side, opponent_elo))
    return examples, states
