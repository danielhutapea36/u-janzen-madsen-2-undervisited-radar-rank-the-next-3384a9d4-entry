#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (one case per run in the make.fun sandbox; falls back to
stdin when /input does not exist, e.g. local testing) and writes
{"ranked": [...]} to /output/<id>.out (or stdout in the fallback).

Scoring story
-------------
A game breaks out when its total visits reach 100,000 within the 30 days
after the snapshot. Most eligible games never get close, so the program
scores every eligible game (visits < 25,000) with a logistic model fitted
on the kit's 12 public practice snapshots (2,325 eligible games, 68
breakouts) and keeps only the games whose breakout probability clears a
threshold. The features are all computed from the snapshot itself:

* level: log of the last-day and last-3-day visit counts;
* momentum: log-slope of daily visits over 14 and 7 days, last-3-days
  vs previous-3-days growth, last-7 vs first-7 growth, and recency
  (last-3 vs last-7 average);
* staying power: favorites per visit and average session length, each
  also interacted with the growth slope -- in the practice data, growth
  only turns into a breakout when players favourite the game and stay
  in it;
* spike penalty: the biggest single day's share of the 14-day total and
  the coefficient of variation -- a game carried by one spike fades;
* age: log days since release, plus a new-launch flag (<= 3 days old
  with <= 3 non-zero days), because a fresh launch with a strong first
  day can break out from almost no history;
* headroom: log total visits (games already near 25k need less growth).

The week itself is classified from the whole platform (all games,
eligible or not): the ratio of the platform's last-7-days to first-7-days
daily visits, the median log-slope across games, and the share of games
growing faster than 10%/day. In a week where nothing breaks out the
platform drifts flat or down and almost no game grows fast, so the
program answers with an empty list -- any pick scores 0 there, while an
empty list scores 1. Otherwise the list is capped by week kind (quiet
5, normal 8, viral 10) because each wrong pick past the number of true
breakouts dilutes the score.

Deterministic: pure standard library, no randomness, no network, no
clock, no files outside the snapshot. Two runs over the same snapshot
write the same bytes.
"""

import json
import math
import os
import sys

# Logistic model fitted (ordinary gradient descent, L2 = 0.5, 300 steps) on
# the kit's 12 public practice snapshots. Weights apply to standardised
# features: z = BIAS + sum(W[i] * (x[i] - MU[i]) / SD[i]).
W = [
    0.2200,   # log1p(last-3-day mean)
    0.1201,   # log1p(14-day total)
    0.2814,   # 14-day log-slope
    -0.4417,  # 7-day log-slope
    -0.0007,  # log(last-7 / first-7)
    0.2758,   # favorites rate (x5, clipped to [0, 1])
    0.2140,   # avg session minutes (/10, clipped to [0, 3])
    -0.4375,  # log(days since release)
    -0.0667,  # biggest day's share of the 14-day total
    0.1344,   # new launch (age <= 3 and <= 3 non-zero days)
    0.2997,   # recency: log(last-3 / last-7)
    0.0958,   # share of non-zero days
    0.6722,   # log1p(last-day visits)
    -0.0210,  # log(total visits)
    0.1490,   # recent growth: log(last-3 / previous-3)
    -0.4886,  # coefficient of variation of daily visits
    0.1047,   # 14-day log-slope x favorites rate
    0.1281,   # 14-day log-slope x session length
    0.4669,   # log1p(last-3-day mean) x 14-day log-slope
]
BIAS = -4.3763
MU = [
    4.7122, 7.053, 0.0153, 0.0146, 0.5743, 0.2623, 1.3718, 3.5728,
    0.2059, 0.0955, 0.0939, 0.8523, 4.7275, 8.0603, 0.1987, 0.7132,
    0.0043, 0.0229, 0.099,
]
SD = [
    1.5461, 1.4715, 0.0867, 0.1256, 0.9068, 0.1492, 0.7252, 1.5817,
    0.1832, 0.2939, 0.3758, 0.2877, 1.571, 1.315, 0.6518, 0.7387,
    0.0259, 0.1318, 0.5059,
]

THRESHOLD = 0.15
CAPS = {"quiet": 5, "normal": 8, "viral": 10}


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log_slope(daily, win):
    seg = daily[-win:]
    pts = [(i, math.log(y)) for i, y in enumerate(seg) if y > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    var = sum((p[0] - mx) ** 2 for p in pts)
    if var == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / var


def _features(game):
    d = [max(0, int(v)) for v in game.get("daily_visits") or []]
    n = len(d)
    if n == 0:
        d = [0]
        n = 1
    total14 = sum(d)
    last = d[-1]
    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    first7 = sum(d[:7]) / min(7, n)
    prev3 = sum(d[-6:-3]) / 3 if n >= 6 else last3
    visits = max(0, int(game.get("visits") or 0))
    fav = (game.get("favorites") or 0) / visits if visits else 0.0
    sess = float(game.get("avg_session_min") or 0.0)
    age = max(1, int(game.get("days_since_release") or 1))
    nz = sum(1 for y in d if y > 0)
    mean = total14 / n
    var = sum((y - mean) ** 2 for y in d) / n
    cv = math.sqrt(var) / (mean + 1.0)
    ls14 = _clip(_log_slope(d, 14), -0.3, 0.4)
    ls7 = _clip(_log_slope(d, 7), -0.3, 0.4)
    fav5 = _clip(fav, 0.0, 0.2) * 5.0
    sess10 = _clip(sess, 0.0, 30.0) / 10.0
    return [
        math.log1p(last3),
        math.log1p(total14),
        ls14,
        ls7,
        _clip(math.log((last7 + 1.0) / (first7 + 1.0)), -1.0, 2.0),
        fav5,
        sess10,
        math.log(age),
        (max(d) / total14) if total14 else 0.0,
        1.0 if (age <= 3 and nz <= 3) else 0.0,
        _clip(math.log((last3 + 1.0) / (last7 + 1.0)), -1.0, 1.5),
        nz / n,
        math.log1p(last),
        math.log(visits + 1),
        _clip(math.log((last3 + 1.0) / (prev3 + 1.0)), -1.5, 1.5),
        _clip(cv, 0.0, 3.0),
        ls14 * fav5,
        ls14 * sess10,
        math.log1p(last3) * ls14,
    ]


def _probability(game):
    x = _features(game)
    z = BIAS
    for w, xi, mu, sd in zip(W, x, MU, SD):
        z += w * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    e = math.exp(z)
    return e / (1.0 + e)


def _week_kind(games):
    if not games:
        return "none"
    totals = []
    for day in range(14):
        totals.append(sum(
            (g.get("daily_visits") or [0] * 14)[day]
            if len(g.get("daily_visits") or []) > day else 0
            for g in games
        ))
    first = sum(totals[:7]) / 7.0
    last = sum(totals[-7:]) / 7.0
    drift = (last / first) if first > 0 else 1.0
    slopes = []
    for g in games:
        d = g.get("daily_visits") or []
        if sum(1 for y in d if y > 0) >= 7:
            slopes.append(_log_slope([max(0, int(v)) for v in d], 14))
    if not slopes:
        return "none"
    slopes.sort()
    med = slopes[len(slopes) // 2]
    frac = sum(1 for s in slopes if s > 0.1) / len(slopes)
    if drift < 1.08 and med < -0.012 and frac < 0.08:
        return "none"
    if drift >= 1.25 and med >= 0.02:
        return "viral"
    if drift < 1.15:
        return "quiet"
    return "normal"


def rank(snapshot):
    games = snapshot.get("games") or []
    kind = _week_kind(games)
    if kind == "none":
        return []
    scored = []
    for g in games:
        try:
            visits = int(g.get("visits"))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        scored.append((_probability(g), gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    cap = CAPS[kind]
    return [gid for p, gid in scored if p >= THRESHOLD][:cap]


def _process(text):
    try:
        snapshot = json.loads(text)
    except (ValueError, TypeError):
        snapshot = {}
    if not isinstance(snapshot, dict):
        snapshot = {}
    return json.dumps({"ranked": rank(snapshot)}, separators=(",", ":")) + "\n"


def main():
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return 0
        for name in names:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                text = fh.read()
            out = _process(text)
            with open(os.path.join(out_dir, name[:-3] + ".out"),
                      "w", encoding="utf-8") as fh:
                fh.write(out)
        return 0
    sys.stdout.write(_process(sys.stdin.read()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
