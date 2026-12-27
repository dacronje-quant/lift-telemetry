"""The exercise page: one view per exercise, across all workouts.

    python -m vbt.exercises            # -> reports/exercises.html

For each exercise: is the same weight moving faster than before, what every rep of the last
sets looked like (weight x speed), the shape of one rep, totals and the muscles it trains.

Speed is the average upward speed of the wrist while lifting (m/s). A set's number is the
mean of its three fastest trusted reps (`rep_speeds` in analysis.json): the slow first rep out
of the rack, fatigue at the end of longer sets and tracking glitches stay out, so sets of 4 and
8 reps at one weight compare fairly (bench 80 kg on 2026-12-05: 0.26, 0.26, 0.25 m/s).

A change counts as faster or slower only when it is larger than your sets at one weight
differ within a single workout (`noise`, twice the standard error).

Reads data/sessions/*/analysis.json and data/fingerprints.json; computes nothing from sensors.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import fingerprint
from .catalog import resolve_exercise
from .io import is_excluded
from .recovery import _BACK_X, _BODY, _FRONT_X, _SHAPES, _smooth_path
from .workout import PROFILES, canonical_name, same_exercise

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
TEMPLATE = Path(__file__).resolve().parent / "templates/exercises.html"
OUT = ROOT / "reports/exercises.html"
TOP_REPS = 3
RECENT_SETS = 10
NOISE_DOF = 4            # repeated sets an exercise needs before its own spread is used


def set_speed(speeds):
    """One number for a set: mean of its TOP_REPS fastest trusted reps, or None.

    In a set of 3 only the best 2 count: the slow first rep would pull short sets down."""
    if not speeds or len(speeds) < 2:
        return None
    return round(float(np.mean(sorted(speeds)[-max(2, min(TOP_REPS, len(speeds) - 1)):])), 3)


def noise(sets, min_dof=NOISE_DOF):
    """How much sets at one weight differ within one workout (standard deviation, m/s).

    None with too few repeated sets to tell: the page then uses the median of your other lifts,
    or what little there is of this one if that is larger."""
    groups = defaultdict(list)
    for s in sets:
        groups[s["date"], s["kg"], bool(s.get("warmup"))].append(s["speed"])
    dev = [(v - np.mean(g)) ** 2 for g in groups.values() if len(g) > 1 for v in g]
    dof = sum(len(g) - 1 for g in groups.values() if len(g) > 1)
    return float(np.sqrt(sum(dev) / dof)) if dof >= min_dof else None


def compare(old, new, sd):
    """Two days at one weight -> (change in %, 'faster' / 'slower' / 'same')."""
    a, b = float(np.mean(old)), float(np.mean(new))
    need = 2 * sd * np.sqrt(1 / len(old) + 1 / len(new))
    return round(100 * (b / a - 1), 1), "same" if abs(b - a) <= need else "faster" if b > a else "slower"


def trends(sets, sd):
    """Per weight: daily speeds, the change since the time before and, from 3 days on, since the first.

    Like is compared with like: warm-ups with warm-ups, working sets with working sets. (Bench
    70 kg looked 40% slower since 2026-11-01, when it was a hard set of 6 and later a warm-up of 3.)
    A day with both counts by its working sets."""
    by = defaultdict(lambda: defaultdict(list))
    for s in sets:
        by[s["kg"]][s["date"]].append(s)
    out = []
    for kg, days in sorted(by.items()):
        v, warm = {}, {}
        for d, rows in sorted(days.items()):
            warm[d] = all(r.get("warmup") for r in rows)
            v[d] = [r["speed"] for r in rows if bool(r.get("warmup")) == warm[d]]
        last = max(v)
        like = [d for d in v if warm[d] == warm[last]]
        row = {"kg": kg, "days": [{"date": d, "speed": round(float(np.mean(v[d])), 3), "warmup": warm[d]} for d in v]}
        if len(like) > 1:
            row["change"], row["verdict"] = compare(v[like[-2]], v[last], sd)
        if len(like) > 2:
            row["since_first"] = compare(v[like[0]], v[last], sd)
        out.append(row)
    return out


def rep_shape(shape, period_s, rest="top"):
    """A fingerprint -> height of the wrist through one rep (cm), starting at the rest point."""
    y = 100 * fingerprint.height(shape, period_s)
    y = np.roll(y, -int(np.argmax(y) if rest == "top" else np.argmin(y)))
    return [round(float(x), 1) for x in np.r_[y, y[0]] - y[0]]


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def collect(root=SESSIONS):
    root = Path(root)
    sets = defaultdict(list)
    for p in sorted(root.glob("*/analysis.json")):
        a = json.loads(p.read_text())
        trusted = not is_excluded(p.parent)
        for s in a["sets"]:
            speed = set_speed(s.get("rep_speeds")) if trusted and not s.get("unsure") else None
            sets[canonical_name(s["label"])].append({
                "date": a["date"], "key": s["key"], "i": s["i"], "kg": s["kg"], "reps": s["logged_reps"], "speed": speed,
                "warmup": bool(s.get("warmup")),
                "speeds": s.get("rep_speeds") if speed else None})
    lib = fingerprint.load(root)
    out = []
    for name, rows in sets.items():
        mine = [r for r in (lib.rows if lib else []) if same_exercise(r[2], name)]
        if not mine:
            continue                                        # never checked: nothing to show yet
        prof = PROFILES.get(rows[0]["key"], PROFILES["auto"])
        visible = prof.get("visible", True)
        timed = [r for r in rows if r["speed"] and r["kg"]] if visible else []
        info = resolve_exercise(name)
        last = max(r[0] for r in mine)
        shapes = [(r[0] == last, rep_shape(r[3], r[4], prof["rest"]), r[4]) for r in mine] if visible else []
        best = max(rows, key=lambda r: (r["kg"] or 0, r["reps"] or 0))
        out.append({
            "id": _slug(name), "name": name, "per_side": prof["bouts"] > 1, "floor": rows[0]["key"] == "deadlift",
            "primary": info["primary_muscles"], "secondary": info["secondary_muscles"],
            "n_sets": len(rows), "n_reps": sum(r["reps"] or 0 for r in rows),
            "volume": round(sum((r["kg"] or 0) * (r["reps"] or 0) for r in rows)),
            "n_workouts": len({r["date"] for r in rows}), "last": max(r["date"] for r in rows),
            "best": {k: best[k] for k in ("kg", "reps", "date")},
            "sets": [{k: r[k] for k in ("date", "i", "kg", "reps", "speed", "warmup")} for r in timed],
            "recent": [{k: r[k] for k in ("date", "i", "kg", "speeds")}
                       for r in sorted(timed, key=lambda r: (r["date"], r["i"]))[-RECENT_SETS:]],
            "shape": {"last": [s for new, s, _ in shapes if new], "before": [s for new, s, _ in shapes if not new][-RECENT_SETS:],
                      "rep_s": round(float(np.median([t for new, _, t in shapes if new])), 1), "date": last} if shapes else None})
    sds = {e["id"]: noise(e["sets"]) for e in out}
    typical = float(np.median([v for v in sds.values() if v])) if any(sds.values()) else 0.03
    for e in out:
        e["noise"] = round(max(sds[e["id"]] or max(typical, noise(e["sets"], 1) or 0), 0.01), 3)
        e["trends"] = trends(e["sets"], e["noise"])
    return {"exercises": sorted(out, key=lambda e: (-e["n_sets"], e["name"]))}


def body():
    """Outline and muscle paths, front and back."""
    side = {"front": _FRONT_X, "back": _BACK_X}
    return {"outline": {k: _smooth_path([(x, y) for x, y in _BODY] + [(-x, y) for x, y in reversed(_BODY)]) for k in side},
            "muscles": {m: [["front" if cx == _FRONT_X else "back",
                             " ".join(_smooth_path((sg * x, y) for x, y in pts) for sg in (-1, 1))]
                            for cx, pts in shapes] for m, shapes in _SHAPES.items()}}


def build(root=SESSIONS, out=OUT):
    data = json.dumps({**collect(root), "body": body()}, separators=(",", ":")).replace("</", "<\\/")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text().replace("/*DATA*/", data))
    return out


def main(argv=None):
    p = build()
    print("exercise page:", p, p.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    sys.exit(main())
