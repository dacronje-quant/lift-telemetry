"""AirPods next to the watch: an independent second sensor, on the head.

The watch sees the hand, AirPods see the body. In a squat, deadlift, lunge, pull-up, dip or
push-up the head travels with the rep, so it can be counted a second time from a sensor that
never touches the bar. In a bench press, curl or pulldown the head stays still: AirPods can't
count those, and this module doesn't try.

What it does with that, per set (`head` in analysis.json):

* "count": reps counted from the head's own vertical travel (body-moving lifts only);
* "trimmed": the watch's count minus setup cycles the head took no part in (see `trim`);
* "posture", "tilt_deg", "travel_cm", "wrist_corr": how the head was held and moved
  (vbt.head_motion, which also uses them to tell lifts apart);
* "agrees": the head and the watch gave the same number.

The watch count stays the count until AirPods have *earned* an exercise: `earned` lists those
where "count" or "trimmed" was closer to the log than the watch over >= 2 other checked
workouts, and worse on none of them. Same rule as vbt.personal: evidence, never the workout
being reported. Lifts the watch can't see at all (pull-ups) are counted from the head at once.

    python -m vbt.head          # watch vs AirPods vs log, per exercise, and what is earned
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .core import vertical_acceleration
from .io import is_excluded
from .head_motion import filter_deadlift_floor_contacts, has_head, head_edge_range
from .workout import (PROFILES, analyze_set, canonical_name, exercise_words, floor_contacts,
                      position, resample)

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
FILE = "head_25hz.csv.gz"
MIN_COVERAGE = 0.95     # share of a set AirPods must have recorded to say anything about it
MIN_WORKOUTS = 2        # checked workouts needed before AirPods may set the count

# lifts where the head travels with the body -> where a rep rests
BODY_LIFTS = {"squat": "top", "bss": "top", "lunge": "top", "deadlift": "bottom", "rdl": "top"}
_BODYWEIGHT = [({"pull", "up"}, "bottom"), ({"chin", "up"}, "bottom"),
               ({"push", "up"}, "top"), ({"dip"}, "top")]


def head_profile(key, label=""):
    """Counting profile for a head-worn sensor, or None when the head doesn't do the rep."""
    rest = BODY_LIFTS.get(key)
    if key == "bodyweight":
        words = {"up" if w == "ups" else w for w in exercise_words(label)}
        rest = next((r for w, r in _BODYWEIGHT if w <= words), None)
    if rest is None:
        return None
    # height only, and no floor contacts: the plates' jolt reaches the wrist, not the ears
    return {**PROFILES[key], "channel": "pos", "rest": rest, "floor": False}


def covered(head, t0, t1):
    """Share of [t0, t1] AirPods recorded (they start late, drop out, or get taken out)."""
    t = head["t"]
    m = (t >= t0) & (t <= t1)
    if not m.any():
        return 0.0
    inside = (min(t1, t[-1]) - max(t0, t[0])) / max(t1 - t0, 1e-9)
    return float(inside * (head["valid"][m].mean() if "valid" in head else 1.0))


def analyze(head, t0, t1, key, label, watch_count):
    """What the head did during one set; see the module docstring."""
    cov = covered(head, t0, t1)
    out = {"coverage": round(cov, 2), "count": None, "travel_cm": None, "agrees": None}
    if cov < MIN_COVERAGE or t1 - t0 < 3.0:
        return out
    d = resample(head, t0, t1, 50.0)
    m = (d["t"] >= t0) & (d["t"] <= t1)
    pos = position(vertical_acceleration(d["acc"], d["grav"]), 50.0)[m]
    out["travel_cm"] = round(float(100 * (np.percentile(pos, 95) - np.percentile(pos, 5))), 1)
    prof = head_profile(key, label)
    if prof is not None:
        n = analyze_set(head, t0, t1, key, profile=prof)["rep_count"]
        if n:
            out.update(count=int(n), agrees=bool(n == watch_count))
    return out


TRIMMED = ("squat", "bss", "lunge", "bench", "deadlift")     # lifts `trim` has a rule for


def trim(data, res, t0, t1, key, watch_count):
    """The watch's count without cycles that AirPods say were setup: a walk-out or re-rack (head
    didn't go down with the wrist), sitting up from the bench, a jolt before the first pull.
    None where there is no rule for the lift or AirPods didn't cover the set."""
    reps = res["reps"]
    if key not in TRIMMED or not reps or not has_head(data, t0, t1):
        return None
    if (res.get("floor_reps") or 0) >= 2:
        n = len(filter_deadlift_floor_contacts(data, floor_contacts(data, t0, t1), t0, t1))
        return n if n >= 2 else watch_count
    found = head_edge_range(data, reps, key)
    if found is None:
        return watch_count
    seen = res.get("edge_range") or (0, len(reps))          # what the fingerprints already dropped
    return min(found[1], seen[1]) - max(found[0], seen[0])


def clock_check(watch, head, max_lag_s=10.0, fs=5.0):
    """(lag in s, correlation) that best lines up how much the wrist and the head move.

    Diagnostic only: walking between sets shows on both, so on one shared clock it peaks near
    0. Positive = the head recording runs late. Nothing is shifted by it.
    """
    t0, t1 = max(watch["t"][0], head["t"][0]), min(watch["t"][-1], head["t"][-1])
    if t1 - t0 < 120:
        return None
    tu = np.arange(t0, t1, 1 / fs)

    def energy(x):
        e = np.convolve(np.linalg.norm(x["acc"], axis=1), np.ones(25) / 25, "same")   # 1 s at 25 Hz
        return np.log(np.interp(tu, x["t"], e) + 0.05)
    a, b = energy(watch), energy(head)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return None
    k = int(max_lag_s * fs)
    corr = {j: float(np.corrcoef(a[max(0, -j):len(a) - max(0, j)], b[max(0, j):len(b) - max(0, -j)])[0, 1])
            for j in range(-k, k + 1)}
    j = max(corr, key=corr.get)
    return round(j / fs, 1), round(corr[j], 2)


# ------------------------------------------------------------------ has it earned the count?
METHODS = {"count": "AirPods", "trimmed": "watch, setup trimmed by AirPods"}


def table(root=SESSIONS, exclude=None):
    """{exercise: {method: {n, watch_exact, exact, sides, sessions: {sid: [watch miss, miss]}, earned}}}
    over the checked sets where watch and method both counted and the logged count is trusted."""
    by = {}
    for p in sorted(Path(root).glob("*/analysis.json")):
        sid = p.parent.name
        if sid == exclude or is_excluded(p.parent):
            continue
        a = json.loads(p.read_text(encoding="utf-8"))
        if a.get("windows_source") not in ("manual", "reviewed"):
            continue
        for s in a["sets"]:
            h = s.get("head") or {}
            if s.get("skipped") or s.get("unsure") or s.get("reps_unsure") or h.get("only"):
                continue
            sides = 2 if s.get("per_unit") else 1           # logged per leg, counted over both
            logged, w = s["logged_reps"] * sides, s.get("watch_reps")
            for m in METHODS:
                if h.get(m) is None:
                    continue
                r = by.setdefault(canonical_name(s["label"]), {}).setdefault(
                    m, {"n": 0, "watch_exact": 0, "exact": 0, "sides": sides, "sessions": {}})
                r["n"] += 1
                r["watch_exact"] += w == logged
                r["exact"] += h[m] == logged
                miss = r["sessions"].setdefault(sid, [0, 0])
                miss[0] += abs(w - logged)
                miss[1] += abs(h[m] - logged)
    for r in (r for ways in by.values() for r in ways.values()):
        miss = list(r["sessions"].values())
        # one-sided lifts are shown but keep the watch: one head count can't be split per leg
        r["earned"] = bool(r["sides"] == 1 and len(miss) >= MIN_WORKOUTS
                           and all(h <= w for w, h in miss)
                           and sum(h for _, h in miss) < sum(w for w, _ in miss)
                           and r["exact"] > r["watch_exact"])
    return by


def earned(root=SESSIONS, exclude=None):
    """{exercise: method} whose count AirPods may set in a report on session `exclude`."""
    out = {}
    for ex, ways in table(root, exclude).items():
        good = {m: sum(h for _, h in r["sessions"].values()) / r["n"] for m, r in ways.items() if r["earned"]}
        if good:
            out[ex] = min(good, key=good.get)
    return out


def main(argv=None):
    argparse.ArgumentParser(prog="python -m vbt.head", description=__doc__.split("\n\n")[0]).parse_args(argv)
    t = table()
    if not t:
        print("No checked workout with AirPods yet. Start the recording on the iPhone with "
              "Headphone Motion and the watch's Wrist Motion on.")
        return
    use = earned()
    print(f"{'exercise':34} {'sets':>4} {'watch':>6} {'AirPods':>8} {'trimmed':>8}  "
          "count comes from   (columns: sets exactly as logged)")
    for ex, ways in t.items():
        any_ = next(iter(ways.values()))
        cell = [str(ways[m]["exact"]) if m in ways else "-" for m in METHODS]
        why = METHODS[use[ex]] if ex in use else f"watch ({len(any_['sessions'])} workout(s) compared)"
        print(f"{ex[:34]:34} {any_['n']:>4} {any_['watch_exact']:>6} {cell[0]:>8} {cell[1]:>8}  {why}")


if __name__ == "__main__":
    main()
