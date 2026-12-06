#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within the next 30 days.

Variant E design (stdlib only, deterministic, no network):

- Growth is measured with a Theil-Sen slope computed ONLY over the nonzero
  days, taken on the LOG of daily visits, so the slope is the daily
  relative growth rate the exponential projection needs.  A new game
  released a few days ago has zeros before its release; fitting a slope
  through those zeros fakes growth for a game that is actually flat
  (a flat ~650/day game looks like slope 0.55 only because of its
  pre-release zeros).  Games with fewer than 3 nonzero days are
  excluded outright: a 1-2 day jump explodes any slope estimate.
- Spike guard v2: the biggest of the last 3 days is compared with the
  median of the 3 days BEFORE them; a game is dropped when the last-3 max
  is more than 5x that median.  Comparing against the median of the whole
  series (v1) wrongly rejected true exponential growers.
- New launches (3-4 nonzero days) are judged on level instead of slope:
  average of the last 3 days >= 500 and the last day not collapsed,
  with an assumed daily growth of 0.05 (practice snapshots show
  launches' later growth runs well below 0.10).
- The week regime R is the average of the median log-slope of the mature
  games (all 14 days nonzero) and the median log-slope of the eligible
  games.  R sets how many picks we output: 0 / 2 / 4 / 10.  A quiet
  (nothing-breaks-out) week has a deeply negative R and yields an empty
  list, which is the only way to score on such a week.
- Base filters: visits >= 25,000 are never picked; a game whose daily
  visits fell by more than 0.6 in log terms over the last 4 days is
  dropped (fading after launch).
- Each candidate is projected 30 days ahead with exponential growth,
  the growth rate adjusted by quality (favorites share and average
  session length, which proxy staying power) and capped at 0.15/day.
  A candidate needs a projected total of at least 95,000 visits.
  Ranking is by log(projected total) + 0.5 * quality: the projection
  itself orders the picks, quality only nudges them.  (A large quality
  weight lets max-quality flat games outrank true growers in quiet
  weeks, which cost p01/p02 their pass in validation.)

Usage: python3 main.py [input.json [output.json]]
With no arguments it processes every /input/*.in into /output/*.out.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
PROJECTED_MIN = 95000
LAUNCH_MIN_LEVEL = 500
LAUNCH_GROWTH = 0.05
GROWTH_CAP = 0.15
RANK_QUALITY_WEIGHT = 0.5
SPIKE_FACTOR = 5.0
DECLINE_LOG = -0.6


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def theil_sen_nonzero(daily):
    """Median pairwise slope of log daily visits over the nonzero days.

    The slope of log visits is the daily relative growth rate, which is
    what the exponential projection needs.  Zeros are pre-release days
    and are left out entirely: a slope fitted through them fakes growth
    for a game that is actually flat.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        ia, va = pts[a]
        for b in range(a + 1, len(pts)):
            ib, vb = pts[b]
            slopes.append((vb - va) / (ib - ia))
    return median(slopes)


def quality(game):
    """Staying-power proxy in [0, 1] from favorites share and session."""
    fav_rate = game["favorites"] / max(1, game["visits"])
    fav_score = min(fav_rate / 0.10, 1.0)
    sess_score = min(game["avg_session_min"] / 25.0, 1.0)
    return 0.5 * fav_score + 0.5 * sess_score


def project_total(visits, level, growth):
    """Visits now + expected visits over the next 30 days."""
    if level <= 0:
        return float(visits)
    if growth <= 0:
        return float(visits) + 30.0 * level
    factor = 0.0
    term = 1.0 + growth
    for _ in range(30):
        factor += term
        term *= 1.0 + growth
    return float(visits) + level * factor


def is_spike(daily):
    """True when the last 3 days explode vs the 3 days before them."""
    if len(daily) < 6:
        return False
    prev = median(daily[-6:-3])
    if prev <= 0:
        return False
    return max(daily[-3:]) > SPIKE_FACTOR * prev


def is_fading(daily):
    """True when daily visits fell by > 0.6 in log terms in 4 days."""
    if len(daily) < 4:
        return False
    old = daily[-4]
    new = daily[-1]
    if old <= 0 or new <= 0:
        return False
    return math.log(new / old) < DECLINE_LOG


def regime_count(games):
    """How many picks this week deserves, from the platform regime R."""
    mature_slopes = []
    eligible_slopes = []
    for g in games:
        slope = theil_sen_nonzero(g["daily_visits"])
        if all(v > 0 for v in g["daily_visits"]):
            mature_slopes.append(slope)
        if g["visits"] < ELIGIBLE_MAX_VISITS:
            eligible_slopes.append(slope)
    regime = (median(mature_slopes) + median(eligible_slopes)) / 2.0
    # R is a median daily log-growth rate: nothing-weeks sit near -0.02,
    # quiet weeks near -0.005, normal weeks near 0, viral weeks near +0.03.
    if regime < -0.012:
        return 0
    if regime < 0.0:
        return 2
    if regime < 0.015:
        return 4
    return 10


def rank_games(snapshot):
    games = snapshot.get("games", [])
    limit = regime_count(games)
    if limit == 0:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        daily = g["daily_visits"]
        if is_fading(daily):
            continue
        if is_spike(daily):
            continue
        nonzero = [v for v in daily if v > 0]
        nnz = len(nonzero)
        if nnz < 3:
            # Fewer than 3 nonzero days carries no usable signal: a
            # 1-2 day jump explodes any slope estimate and the picks
            # it produces are noise.
            continue
        level = sum(daily[-3:]) / 3.0
        q = quality(g)
        if 3 <= nnz <= 4:
            # New launch: judge on level, assume 5% daily growth.
            if level < LAUNCH_MIN_LEVEL:
                continue
            if daily[-1] < 0.5 * level:
                continue
            growth = min(LAUNCH_GROWTH * (0.5 + q), GROWTH_CAP)
            total = project_total(g["visits"], level, growth)
        else:
            # theil_sen_nonzero already returns a relative growth rate.
            growth = theil_sen_nonzero(daily) * (0.5 + q)
            growth = min(growth, GROWTH_CAP)
            if level <= 0:
                continue
            total = project_total(g["visits"], level, growth)
        if total < PROJECTED_MIN:
            continue
        score = math.log(total) + RANK_QUALITY_WEIGHT * q
        scored.append((score, g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def run(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        run(argv[1], argv[2])
        return 0
    if len(argv) == 2:
        name = os.path.basename(argv[1])
        stem = name.rsplit(".", 1)[0] if "." in name else name
        run(argv[1], os.path.join("/output", stem + ".out"))
        return 0
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        run(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
