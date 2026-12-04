# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/encoderrrr/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/encoderrrr/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty: given one snapshot of Roblox game records, it ranks the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

## How it runs

`main.py` (Python 3.13, standard library only) reads each `*.in` file in
`/input` and writes the matching `*.out` file in `/output`:

```json
{"ranked": ["g123", "g45"]}
```

At most 10 ids, each an eligible game in the snapshot, likeliest breakout
first; the empty list is a valid answer. One run takes ~30 ms per snapshot
on a single CPU, far inside the 2-second cap. No network, no randomness:
two runs write identical bytes.

Local test with the kit's practice snapshots:

```sh
MAKEFUN_INPUT_DIR=<kit>/examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

## How it works

A logistic model fitted on the kit's 12 public practice snapshots scores
every eligible game for P(breakout). Its features come from the game's own
history only:

* **Robust trend fit.** A log-linear fit of the 14 daily visit counts,
  with single-day spikes detected and dropped before fitting, gives the
  current daily level and the sustained daily growth rate. Spiky one-day
  jumps are distrusted — they fade within days — while smooth, sustained
  growth is trusted.
* **Required growth.** The daily growth rate the game still needs to reach
  100,000 visits in 30 days, and the margin between its sustained growth
  and that requirement.
* **Recent momentum.** The mean of the last three observed days against the
  fitted level — a game whose last days already run above its trend is
  likelier to keep climbing.
* **Staying power.** The share of visits that became favorites and the
  average session length — the signals that growth will last.
* **Age and history.** How old the game is and how many days of history it
  has; growth measured on only a day or two of history is shrunk toward
  zero, and games over 60 days old are discounted.
* **Week kind.** The platform-wide drift of the established games shows
  whether the week is quiet, normal, viral, or a week where nothing broke
  out.

How many games to list is decided from the week itself: the expected
number of breakouts is the sum of the probabilities over all eligible
games, so viral weeks list up to 10 and quiet weeks only a few. When the
platform is flat and the established games are shrinking, the week looks
like a nothing-broke-out week and the answer is the empty list — on such a
week any pick scores 0, while the empty list scores 1.

Names, creators, ids and dates carry no signal and are never used.

## Practice results

Local grade on the kit's 13 public examples (`grade-local`, process
driver): **76 of 100 points, 10 of 13 cases passed** — the brief's example
and 9 of the 12 practice snapshots, including all three nothing-broke-out
weeks (answered with the empty list). The three misses are quiet weeks
(p01 0.23, p02 0.20, p06 0.31), where only 2–7 games broke out and several
of them were flat at the snapshot and took off only inside the 30 days
after it, which nothing in the snapshot shows. Leave-one-case-out
cross-validation of the same design gives total DCG 7.27/12, 8 of 12 cases
at or above the 0.4 bar.

## License

MIT — see [LICENSE](LICENSE).
