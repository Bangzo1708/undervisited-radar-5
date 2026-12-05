"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days.

Method: estimate each game's current daily level (median of the last 3 days)
and its sustained log-growth rate (robust Theil-Sen slope over nonzero days
only, so a launch's pre-release zeros cannot fake growth), project 30 days
of exponential growth, and rank by log(projected total) + 8 * growth rate.
A jump guard rejects one-day spikes (recent max far above the 3 days before
it); very young launches (3-4 nonzero days) are scored on level alone with a
fixed modest growth rate. The market regime (median slope of mature games
averaged with the median clean slope of eligible games) decides how many
picks to emit: nothing in a dead week, 2 in a quiet week, 4 in a normal
week, 10 in a viral week.

Reads /input/<id>.in, writes {"ranked": [...]} to /output/<id>.out.
Stdlib only, no network, deterministic.
"""

import json
import math
import os
import sys
from statistics import median


def theil_sen(xs, ys):
    pairs = sorted((ys[j] - ys[i]) / (xs[j] - xs[i])
                   for i in range(len(xs)) for j in range(i + 1, len(xs)))
    n = len(pairs)
    if n == 0:
        return 0.0
    return pairs[n // 2] if n % 2 else (pairs[n // 2 - 1] + pairs[n // 2]) / 2


def log_slope(dv, nonzero_only=True):
    idx = [i for i, v in enumerate(dv) if v > 0] if nonzero_only else list(range(len(dv)))
    if len(idx) < 2:
        return 0.0
    return theil_sen(idx, [math.log(dv[i] + 1) for i in idx])


def quality(g):
    fav = min(g.get("favorites", 0) / max(g.get("visits", 1), 1) / 0.1, 1.0)
    sess = min(g.get("avg_session_min", 0) / 20.0, 1.0)
    return 0.835 + 0.165 * (fav + sess)


def predict(games):
    mature = [log_slope(g.get("daily_visits") or [], False) for g in games
              if sum(1 for v in (g.get("daily_visits") or []) if v > 0) >= 14]
    h = median(mature) if mature else 0.0
    slopes = [log_slope(g.get("daily_visits") or []) for g in games
              if g.get("visits", 25000) < 25000]
    regime = (h + (median(slopes) if slopes else 0.0)) / 2
    n = 0 if regime < -0.011 else 2 if regime < -0.002 else 4 if regime < 0.02 else 10
    if n == 0:
        return []
    cands = []
    for g in games:
        visits = g.get("visits", 25000)
        if visits >= 25000:
            continue
        dv = g.get("daily_visits") or []
        nz = sum(1 for v in dv if v > 0)
        if nz < 3:
            continue
        last3 = dv[-3:]
        prev = median(dv[-6:-3])
        if prev > 0 and max(last3) > 5 * prev:
            continue
        base = median(last3)
        if nz <= 4:
            if sum(last3) / 3 < 500 or dv[-1] < 0.5 * max(last3):
                continue
            q = 0.10 * quality(g)
        else:
            s = log_slope(dv)
            if s <= 0.01:
                continue
            lg = [math.log(v + 1) for v in dv]
            if lg[-1] < max(lg[-4:-1]) - 0.6:
                continue
            q = min(s, 0.18) * quality(g)
        total = visits + base * (math.exp(30 * q) - 1) / q
        if total >= 95000:
            cands.append((math.log(total) + 8 * q, g["id"]))
    cands.sort(key=lambda c: (-c[0], c[1]))
    return [c[1] for c in cands[:n]]


def main():
    if len(sys.argv) >= 3:
        jobs = [(sys.argv[1], sys.argv[2])]
    else:
        try:
            names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        except OSError:
            names = []
        jobs = [(os.path.join("/input", f), os.path.join("/output", f[:-3] + ".out"))
                for f in names]
    for src, dst in jobs:
        with open(src, encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = predict(snap.get("games", []))
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
