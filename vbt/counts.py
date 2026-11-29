"""Rep counts vs your log, per exercise, over every checked workout.

    python -m vbt.counts                 # one line per exercise, worst first
    python -m vbt.counts --sets deadlift # every checked set of exercises matching 'deadlift'

The count is the one the workout reports show (`sensor_reps` in analysis.json, from
checked windows). This is the plain question "how often is the number right?", which
the personal-learning error does not answer: it counts any logged value inside the
[clean cycles, all cycles] range as right (2026-11-29: deadlift read "94% exact" there
while only 3 of 17 report counts matched the log). Sets marked unsure, reps_unsure or
skipped, and workouts excluded from learning, are left out. Run `pipeline run --all`
first so analysis.json reflects the current code.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .io import is_excluded
from .workout import canonical_name

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
TRUSTED = ("reviewed", "manual")


def checked_sets(root=SESSIONS):
    """[(session, set dict from analysis.json)] for every set with a trusted count."""
    out = []
    for sj in sorted(Path(root).glob("*/sets.json")):
        d = sj.parent
        if is_excluded(d) or json.loads(sj.read_text()).get("source") not in TRUSTED:
            continue
        if not (d / "analysis.json").exists():
            continue
        for s in json.loads((d / "analysis.json").read_text())["sets"]:
            if s.get("skipped") or s.get("unsure") or s.get("reps_unsure") or s.get("sensor_reps") is None:
                continue
            out.append((d.name, s))
    return out


def table(root=SESSIONS):
    """{exercise: {n, exact, within1, mae, bias, per_session: {sid: [errors]}}}."""
    by = defaultdict(lambda: defaultdict(list))
    for sid, s in checked_sets(root):
        by[canonical_name(s["label"])][sid].append(s["sensor_reps"] - s["logged_reps"])
    out = {}
    for ex, per in by.items():
        e = [x for v in per.values() for x in v]
        out[ex] = {"n": len(e), "exact": sum(x == 0 for x in e), "within1": sum(abs(x) <= 1 for x in e),
                   "mae": round(sum(abs(x) for x in e) / len(e), 2), "bias": round(sum(e) / len(e), 2),
                   "per_session": dict(per)}
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["exact"] / kv[1]["n"], -kv[1]["n"])))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.counts", description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", metavar="TEXT", help="list every checked set of exercises whose name contains TEXT")
    a = ap.parse_args(argv)
    if a.sets:
        for sid, s in checked_sets():
            if a.sets.lower() in s["label"].lower():
                d = s["sensor_reps"] - s["logged_reps"]
                fl = f" floor {s['floor_reps']}" if s.get("floor_reps") is not None else ""
                print(f"{sid} #{s['i']:<2} {s['label'][:28]:28} {s['kg']:>6} kg  log {s['logged_reps']:>2}  "
                      f"watch {s['sensor_reps']:>2} ({d:+d})  cycles {s.get('cycles', '?')} clean "
                      f"{s.get('clean_reps')}{fl}  {s['flag']}")
        return
    t = table()
    print(f"{'exercise':34} {'sets':>4} {'exact':>6} {'±1':>5} {'MAE':>5} {'bias':>5}  per workout (watch − log)")
    for ex, r in t.items():
        per = "  ".join(f"{sid[5:]}: {' '.join(f'{x:+d}' for x in v)}" for sid, v in r["per_session"].items())
        print(f"{ex[:34]:34} {r['n']:>4} {100 * r['exact'] / r['n']:>5.0f}% {100 * r['within1'] / r['n']:>4.0f}% "
              f"{r['mae']:>5} {r['bias']:>+5}  {per}")
    n = sum(r["n"] for r in t.values())
    print(f"{'all':34} {n:>4} {100 * sum(r['exact'] for r in t.values()) / max(n, 1):>5.0f}% "
          f"{100 * sum(r['within1'] for r in t.values()) / max(n, 1):>4.0f}%")


if __name__ == "__main__":
    main()
