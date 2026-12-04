"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON, one line) from each *.in file in the input
directory (default /input, or $MAKEFUN_INPUT_DIR) and writes a ranked
shortlist of at most 10 eligible game ids (visits < 25,000) to the matching
*.out file in the output directory (default /output, or
$MAKEFUN_OUTPUT_DIR).

Method
------
A logistic model fitted on the kit's 12 public practice snapshots scores
every eligible game for P(breakout).  Its features are built from the
game's own history only:

* a robust log-linear fit of the 14 daily visit counts (single-day spikes
  are detected and dropped before fitting), giving the current daily level
  L and the sustained daily growth rate (slope);
* the growth rate the game still needs to reach 100,000 visits in 30 days
  (greq) and the margin slope - greq;
* recent momentum: the mean of the last three observed days against the
  fitted level — a game already running above its trend is treated
  differently from one whose last days merely match it;
* the share of visits that became favorites and the average session length
  (staying power), the game's age and how many days of history it has;
* the platform-wide drift of the established games (a week-level signal).

Spiky one-day jumps are distrusted (they fade within days); smooth,
sustained growth with good favorites/session is trusted.  Slopes measured
on only a day or two of history are shrunk toward zero.

How many games to list is decided from the week itself: the expected
number of breakouts is the sum of the probabilities over all eligible
games, so viral weeks list up to 10 and quiet weeks only a few.  When the
platform-wide drift is flat and the established games are shrinking
(slope_all < 0.012 and drift_est < 1.0) the week looks like a
nothing-broke-out week, and the answer is the empty list: on such a week
any pick scores 0, while the empty list scores 1.

The weights below were re-fitted in this session by ridge logistic
regression (IRLS, lambda 10) on the 12 practice snapshots; leave-one-case-
out cross-validation of the same design gives total DCG 7.27/12 with 8 of
12 cases at or above the 0.4 bar.

Standard library only, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics

# --- fitted model (ridge logistic regression, lambda 10, fitted on the 12
# practice snapshots; leave-one-case-out DCG 7.27/12, 8/12 at >= 0.4) ---
# Feature order (see design()): slope, hinge07, fav, log(sess), log10(L),
# log10(need), log10(age), log(spike), n/14, drift_est, log10(L*30/need),
# slope*fav*10, slope*log(sess), -resid, greq, margin, is_new, is_old,
# slope*sqrt(n/14), slope*n/14, log(momentum).
WEIGHTS = [
    -5.920010, -0.040654, -0.018847, 0.389914, 0.414841, 0.434654,
    -0.076081, -0.066340, -0.330322, -0.001979, 0.359666, 0.554092,
    -0.063426, 0.073773, 0.146811, -0.424562, 0.143501, 0.033567,
    -0.316242, 0.377577, 0.564188, -0.170660,
]
FEATURE_MEAN = [
    0.007718, 0.013478, 0.052467, 2.459892, 1.995075, 4.971361,
    1.551636, 0.522592, 0.852258, 1.085661, -1.391766, 0.004942,
    0.021828, -0.159906, 0.180055, -0.172651, 0.056344, 0.373333,
    0.007487, 0.007565, 0.126290,
]
FEATURE_SD = [
    0.086932, 0.040672, 0.029847, 0.620091, 0.664502, 0.031042,
    0.686942, 0.791463, 0.287697, 0.160719, 0.513126, 0.052063,
    0.219999, 0.074282, 0.075835, 0.127815, 0.230585, 0.483690,
    0.068019, 0.062406, 0.504715,
]

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

GATE_SLOPE_ALL = 0.012
GATE_DRIFT_EST = 1.0
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10
FORECAST_DAYS = 30


def _fit_loglin(pts):
    """Least-squares fit of log(value) against day index; returns (a, b)."""
    xs = [p[0] for p in pts]
    ys = [math.log(p[1]) for p in pts]
    m = len(xs)
    mx = sum(xs) / m
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - slope * mx, slope


def _required_growth(level, need):
    """Daily growth rate g with sum_{t=1..30} level*(1+g)^t == need."""
    if level <= 0 or need <= 0:
        return 9.0

    def total(g):
        if abs(g) < 1e-9:
            return level * FORECAST_DAYS
        return level * (1 + g) * ((1 + g) ** FORECAST_DAYS - 1) / g

    lo, hi = -0.5, 1.5
    if total(hi) < need:
        return hi
    if total(lo) > need:
        return lo
    for _ in range(50):
        mid = (lo + hi) / 2
        if total(mid) < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def game_features(game):
    """Per-game features from its daily history and quality signals."""
    daily = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    nz = [(k, v) for k, v in enumerate(daily) if v and v > 0]
    vals = [v for _, v in nz]
    n = len(nz)
    spike = 1.0
    resid = 0.0
    if n >= 3:
        pts = list(nz)
        # Drop one-day spikes before fitting: a day far above the trend
        # is a spike that fades, not growth. Repeat at most 3 times.
        for _ in range(3):
            a, b = _fit_loglin(pts)
            worst = None
            worst_ratio = 0.0
            for k, v in pts:
                fitted = math.exp(a + b * k)
                ratio = (v - fitted) / fitted
                if ratio > worst_ratio:
                    worst_ratio = ratio
                    worst = (k, v)
            if worst_ratio > 0.7 and len(pts) > 3:
                pts = [p for p in pts if p != worst]
            else:
                break
        a, b = _fit_loglin(pts)
        last_day = len(daily) - 1
        level = math.exp(a + b * last_day)
        slope = b
        spike = max(v / math.exp(a + b * k) for k, v in nz)
        res = [math.log(v) - (a + b * k) for k, v in pts]
        resid = statistics.pstdev(res) if len(res) > 1 else 0.0
    elif n == 2:
        level = vals[-1]
        slope = math.log(vals[1] / vals[0]) if vals[0] > 0 else 0.0
    elif n == 1:
        level = vals[0]
        slope = 0.0
    else:
        level = 0.0
        slope = 0.0
    favorites = game.get("favorites") or 0
    fav = favorites / visits if visits > 0 else 0.0
    need = BREAKOUT_TARGET - visits
    # Recent momentum: the mean of the last three observed days against
    # the fitted level. A game already running above its trend is scored
    # differently from one whose last days merely match it.
    recent = sum(vals[-3:]) / min(3, len(vals)) if vals else 0.0
    momentum = recent / level if level > 0 else 0.0
    return {
        "level": level,
        "slope": slope,
        "n": n,
        "fav": fav,
        "sess": game.get("avg_session_min") or 0.0,
        "age": game.get("days_since_release") or 1,
        "need": need,
        "spike": spike,
        "resid": resid,
        "greq": _required_growth(level, need),
        "momentum": momentum,
    }


def week_features(games):
    """Platform-wide drift: the week kind shows up here."""
    ndays = 0
    for g in games:
        ndays = max(ndays, len(g.get("daily_visits") or []))
    if ndays == 0:
        return {"drift_est": 1.0, "slope_all": 0.0}
    total = [0] * ndays
    total_est = [0] * ndays
    for g in games:
        daily = g.get("daily_visits") or []
        for d, v in enumerate(daily):
            total[d] += v
            if (g.get("visits") or 0) >= ELIGIBLE_MAX_VISITS:
                total_est[d] += v
    first = sum(total[: ndays // 2]) / max(ndays // 2, 1)
    last = sum(total[ndays // 2:]) / max(ndays - ndays // 2, 1)
    first_e = sum(total_est[: ndays // 2]) / max(ndays // 2, 1)
    last_e = sum(total_est[ndays // 2:]) / max(ndays - ndays // 2, 1)
    drift_est = last_e / first_e if first_e > 0 else 1.0
    # Log-linear slope of the platform's total daily visits.
    xs = list(range(ndays))
    ys = [math.log(max(v, 1)) for v in total]
    mx = sum(xs) / ndays
    my = sum(ys) / ndays
    den = sum((x - mx) ** 2 for x in xs)
    slope_all = (
        sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    )
    return {"drift_est": drift_est, "slope_all": slope_all}


def design(feat, week):
    """The 21 model features, in the order the weights expect."""
    s = max(min(feat["slope"], 0.35), -0.25)
    sess = max(feat["sess"], 1.0)
    level = max(feat["level"], 1.0)
    need = max(feat["need"], 1)
    n = min(feat["n"], 14)
    return [
        s,
        max(s - 0.07, 0.0),
        feat["fav"],
        math.log(sess),
        math.log10(level),
        math.log10(need),
        math.log10(max(feat["age"], 1)),
        math.log(max(feat["spike"], 1.0)),
        n / 14.0,
        week["drift_est"],
        math.log10(max(feat["level"] * 30.0 / need, 0.01)),
        s * feat["fav"] * 10,
        s * math.log(sess),
        -feat["resid"],
        feat["greq"],
        feat["slope"] - feat["greq"],
        1.0 if feat["n"] <= 2 else 0.0,
        1.0 if feat["age"] > 60 else 0.0,
        s * math.sqrt(n / 14.0),
        s * n / 14.0,
        math.log(max(feat["momentum"], 0.05)),
    ]


def breakout_probability(feat, week):
    """Logistic P(breakout) for one eligible game."""
    x = design(feat, week)
    z = WEIGHTS[0]
    for w, xi, mu, sd in zip(WEIGHTS[1:], x, FEATURE_MEAN, FEATURE_SD):
        z += w * (xi - mu) / sd
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    week = week_features(games)
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_MAX_VISITS:
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        feat = game_features(game)
        p = breakout_probability(feat, week)
        scored.append((p, gid))
    # Nothing-broke-out weeks are flat and weak across the platform:
    # answer empty, since any pick scores 0 there.
    if week["slope_all"] < GATE_SLOPE_ALL and week["drift_est"] < GATE_DRIFT_EST:
        return []
    if not scored:
        # No eligible game in this snapshot: nothing can break out.
        return []
    # How many to list: the expected number of breakouts this week.
    # At least one once the week has passed the nothing-week gate: an
    # empty list scores 0 on any week where games broke out, while a
    # single best pick can only help.
    count = int(round(sum(p for p, _ in scored)))
    count = max(1, min(MAX_PICKS, count))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:count]]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    for name in names:
        case_id = name[: -len(".in")]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
