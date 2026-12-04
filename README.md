# u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/danielhutapea36/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/danielhutapea36/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar: a deterministic Python program that ranks Roblox games under 25,000 visits by their probability of passing 100,000 visits within 30 days, fitted on the kit's 12 public practice snapshots.

## How it works

The program reads one snapshot (`{"snapshot_date": ..., "games": [...]}`) from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out` (with a stdin/stdout fallback for local runs). Every eligible game (visits under 25,000) is scored by a logistic model fitted on the kit's 12 public practice snapshots (2,325 eligible games, 68 breakouts), and only games whose breakout probability clears 0.15 are kept, likeliest first, at most ten.

The model's 25 features are all computed from the snapshot itself:

- **Level**: median and trimmed mean of the last 7 daily visits, median of the last 3 days, and log total visits.
- **Momentum**: log-linear growth slope of the daily series after winsorising each day at 3x the series median, second-half vs first-half growth, the slope over the last 7 days only, last-3-days vs prior-3-days, the last day against the recent median, and slope acceleration.
- **Staying power**: the share of visits that became favourites and the average session length, each interacted with growth — in the practice data, growth only turns into a breakout when players favourite the game and stay in it.
- **Spike penalty**: the biggest single day against the recent median and how far daily visits fell after the peak day — a game carried by one spike fades within days.
- **Age and shape**: log days since release, the share of zero days, and young-game / new-launch interactions with level, because a fresh launch with a strong first day can break out from almost no history.
- **Headroom**: how far the game still is from 100,000 visits against what its trimmed recent run-rate would deliver in 30 days.
- **Week**: the platform drift of the snapshot — the median growth of the established games (25,000 visits or more). It separates quiet, normal, viral and dead weeks. In a week whose drift is below -0.11 the list is left empty unless the best candidate's probability reaches 0.50, because the simulation's dead weeks have no breakouts at all.

## Results

Checked with the kit's own checker (`node examples/reference/checker/pack/main.ts`, bar 0.4): 12 of the 13 public examples pass — the brief's example answers exactly `{"ranked": ["g114"]}` and 11 of the 12 practice snapshots pass. The one miss is p01, a quiet week with only 2 breakouts. Leave-one-snapshot-out over the practice set is also 11 of 12. Edge cases (empty snapshot, no eligible game, a single game, all-zero daily visits, invalid JSON) all answer `{"ranked": []}` with exit code 0. Runtime is about 0.2 s per snapshot, inside the 2 s cap; two runs over the same snapshot write identical bytes.

## Files

- `main.py` — the whole program: standard library only, no network.
- `LICENSE` — MIT.
- `.makefun/owner.json` — names the payout wallet for this entry.
