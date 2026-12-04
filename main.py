#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
at most ten game ids: the games under 25,000 total visits most likely to
pass 100,000 visits within the 30 days after the snapshot, likeliest first.

Method
------
A logistic model over 25 per-game features, fitted offline on the kit's 12
public practice snapshots (2,325 eligible games, 68 breakouts). The features
describe a game's recent level and momentum while discounting one-day
spikes, which the kit's rules say fade within days:

  * level: median and trimmed mean of the last 7 daily visits, median of
    the last 3 days, and total visits so far;
  * momentum: log-linear growth slope of the daily series after winsorising
    each day at 3x the series median, second-half vs first-half growth, the
    slope over the last 7 days only, last-3-days vs prior-3-days, and the
    last day against the recent median;
  * staying power: the share of visits that became favourites, the average
    session length, and their interaction with growth;
  * shape: the size of the biggest single day against the median, how far
    daily visits fell after the peak day, the share of zero days, and age;
  * need: how far the game still is from 100,000 visits against what its
    trimmed recent run-rate would deliver in 30 days;
  * week: the platform drift of the snapshot, the median growth of the
    established games (25,000 visits or more), which separates quiet,
    normal, viral and dead weeks.

Decision rule: rank eligible games by breakout probability, keep the top
ten at or above 0.15. In a week whose platform drift is below -0.11 the
simulation's dead weeks live, so the list is left empty unless the best
candidate's probability reaches 0.50.

Practice result (kit checker, bar 0.4): 11 of 12 practice snapshots pass
in-sample, 11 of 12 leave-one-snapshot-out; the brief's example answers
exactly ["g114"]. Edge cases (empty snapshot, no eligible game, a single
game, all-zero daily visits, invalid JSON) all answer {"ranked": []}.

I/O
---
In the grading sandbox the snapshot is the single file in /input and the
answer goes to /output/<id>.out. Run locally it reads the snapshot JSON
from stdin and writes {"ranked": [...]} to stdout. Two runs over the same
snapshot write identical bytes. Pure standard library, no network.
"""

import json
import math
import os
import sys

# Logistic weights in raw feature space, fitted on the 12 public practice
# snapshots (regularised logistic regression, L2 = 3.0). Feature order is
# the order built by game_features() below.
WEIGHTS = [
    0.439267,    # log1p(visits)
    14.71727,    # favourites share
    0.068044,    # average session minutes
    -0.530169,   # log(days since release)
    -1.316413,   # winsorised second-half vs first-half growth
    0.53491,     # winsorised log-linear slope
    0.203654,    # log1p(median of last 7 daily visits)
    0.083252,    # log1p(trimmed mean of last 7 daily visits)
    0.05146,     # log1p(median of last 3 daily visits)
    -0.055765,   # log1p(visits still needed / 30-day run-rate)
    0.004059,    # share of rising days
    -0.104658,   # spike ratio (peak day over median)
    -2.179029,   # fade after the peak day
    2.333151,    # share of zero days
    5.170502,    # snapshot platform drift
    -0.096008,   # young game (<= 7 days) x log1p(last-3 median)
    5.946857,    # growth x favourites share
    3.578672,    # slope x log1p(median of last 7)
    -1.85112,    # log-linear slope over the last 7 days only
    0.424735,    # last day against the recent median
    0.926178,    # last-3-days mean against the prior 3 days
    0.318198,    # log1p(favourites per recent daily visit)
    -6.87142,    # session length x favourites share
    -0.150493,   # launch (<= 3 days) x log1p(last-3 median)
    -5.027458,   # acceleration (last-7 slope minus whole-series slope)
]
INTERCEPT = -9.710382

KEEP_PROBABILITY = 0.15   # a pick must clear this to be listed
DEAD_DRIFT = -0.11        # below this the week looks like a dead week
DEAD_TOP_PROBABILITY = 0.50  # ... unless the best candidate clears this
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def clip(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def log_slope(series):
    """Per-day log growth rate of a least-squares line through log(days)."""
    points = [(i, math.log(v)) for i, v in enumerate(series) if v > 0]
    if len(points) < 3:
        return 0.0
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    top = sum((x - mean_x) * (y - mean_y) for x, y in points)
    bottom = sum((x - mean_x) ** 2 for x, y in points) or 1.0
    return top / bottom


def platform_drift(games):
    """Median growth of the established games: the week's platform drift."""
    ratios = []
    for game in games:
        try:
            visits = float(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits < ELIGIBLE_VISITS:
            continue
        daily = [float(v) for v in game.get("daily_visits") or []]
        if len(daily) < 4:
            continue
        half = len(daily) // 2
        first = sum(daily[:half]) / half
        second = sum(daily[half:]) / (len(daily) - half)
        if first > 0:
            ratios.append(math.log1p(second) - math.log1p(first))
    if not ratios:
        return 0.0
    return median(ratios)


def game_features(game, drift):
    """The 25 features, in WEIGHTS order. Tolerates short or ragged series."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    if not daily:
        daily = [0.0]
    n = len(daily)
    try:
        visits = float(game.get("visits") or 0)
    except (TypeError, ValueError):
        visits = 0.0
    try:
        favourites = float(game.get("favorites") or 0)
    except (TypeError, ValueError):
        favourites = 0.0
    try:
        session = float(game.get("avg_session_min") or 0.0)
    except (TypeError, ValueError):
        session = 0.0
    try:
        age = max(1, int(game.get("days_since_release") or 1))
    except (TypeError, ValueError):
        age = 1

    last7 = daily[-7:]
    last3 = daily[-3:]
    med7 = median(last7)
    med3 = median(last3)
    trimmed7 = sum(sorted(last7)[:-1]) / max(1, len(last7) - 1)

    # Winsorise: cap each day at three times the series median so one
    # viral day cannot masquerade as sustained growth.
    cap = 3.0 * (median(daily) or 1.0)
    winsorised = [min(v, cap) for v in daily]
    slope = clip(log_slope(winsorised), -0.3, 0.3)
    slope_recent = clip(log_slope(winsorised[-7:]), -0.3, 0.3)

    half = max(1, n // 2)
    first_mean = sum(winsorised[:half]) / half
    second_mean = sum(winsorised[half:]) / (n - half)
    growth = clip(math.log1p(second_mean) - math.log1p(first_mean), -2.0, 2.0)

    fav_share = favourites / max(visits, 1.0)
    need = max(0.0, BREAKOUT_VISITS - visits)
    need_ratio = math.log1p(need / max(trimmed7, 1.0) / 30.0)
    rising = sum(
        1 for i in range(1, n) if winsorised[i] >= winsorised[i - 1]
    ) / max(1, n - 1)
    spike = clip(max(daily) / max(med7, 1.0), 0.0, 20.0)

    peak_day = max(range(n), key=lambda i: daily[i])
    after_peak = daily[peak_day + 1:] if peak_day < n - 1 else []
    fade = 0.0
    if after_peak and daily[peak_day] > 0:
        fade = clip(
            1.0 - (sum(after_peak) / len(after_peak)) / daily[peak_day],
            -1.0,
            1.0,
        )
    zero_share = sum(1 for v in daily if v == 0) / n
    young = 1.0 if age <= 7 else 0.0
    launch = 1.0 if age <= 3 else 0.0
    if n >= 6:
        last3_vs_prev3 = clip(
            math.log1p(sum(last3) / 3.0)
            - math.log1p(sum(daily[-6:-3]) / 3.0),
            -2.0,
            2.0,
        )
    else:
        last3_vs_prev3 = 0.0
    last_day_vs_med = clip(
        math.log1p(daily[-1]) - math.log1p(med7), -2.0, 2.0
    )

    level3 = math.log1p(med3)
    level7 = math.log1p(med7)
    return [
        math.log1p(visits),
        fav_share,
        session,
        math.log(age),
        growth,
        slope,
        level7,
        math.log1p(trimmed7),
        level3,
        need_ratio,
        rising,
        spike,
        fade,
        zero_share,
        drift,
        young * level3,
        growth * fav_share,
        slope * level7,
        slope_recent,
        last_day_vs_med,
        last3_vs_prev3,
        math.log1p(favourites / max(med7, 1.0)),
        (session / 20.0) * fav_share,
        launch * level3,
        clip(slope_recent - slope, -0.3, 0.3),
    ]


def breakout_probability(features):
    total = INTERCEPT
    for weight, value in zip(WEIGHTS, features):
        total += weight * value
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total)) if total < 700 else 1.0
    if total < -700:
        return 0.0
    return math.exp(total) / (1.0 + math.exp(total))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        try:
            visits = float(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_VISITS:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        probability = breakout_probability(game_features(game, drift))
        scored.append((probability, game_id))
    if not scored:
        return []
    # Likeliest first; id breaks ties so the order is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if drift < DEAD_DRIFT and scored[0][0] < DEAD_TOP_PROBABILITY:
        return []
    return [
        game_id
        for probability, game_id in scored[:MAX_PICKS]
        if probability >= KEEP_PROBABILITY
    ]


def read_snapshot():
    """Find the snapshot: argv paths, then the sandbox /input, then stdin.

    Returns (snapshot_dict_or_None, case_id_or_None). Any failure yields
    (None, None) so the caller answers with an empty ranking.
    """
    if len(sys.argv) >= 3:
        try:
            with open(sys.argv[1], "r", encoding="utf-8") as handle:
                return json.load(handle), None
        except (OSError, ValueError):
            return None, None
    try:
        inputs = sorted(
            name for name in os.listdir("/input") if name.endswith(".in")
        )
    except OSError:
        inputs = []
    if inputs:
        name = inputs[0]
        try:
            with open(os.path.join("/input", name), "r",
                      encoding="utf-8") as handle:
                return json.load(handle), name[:-3]
        except (OSError, ValueError):
            return None, None
    try:
        text = sys.stdin.read()
    except OSError:
        return None, None
    if not text.strip():
        return None, None
    try:
        return json.loads(text), None
    except ValueError:
        return None, None


def main():
    snapshot, case_id = read_snapshot()
    ranked = rank_snapshot(snapshot) if snapshot is not None else []
    answer = json.dumps({"ranked": ranked}) + "\n"
    if case_id is not None:
        try:
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", case_id + ".out"), "w",
                      encoding="utf-8") as handle:
                handle.write(answer)
            return 0
        except OSError:
            pass
    try:
        sys.stdout.write(answer)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
