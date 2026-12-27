"""One workout replayed the way the watch would show it, as a single HTML page.

    python -m vbt.livepage 2026-12-05 replay.html

The model is trained on the other checked workouts and gets only the day's exercise names (the
plan), never the reps. The log is used after the fact: weights, and where the counts disagree.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from .core import vertical_acceleration
from .live import FS, _sessions, model_from, run, score, session_examples, LiveTracker
from .pipeline import SESSIONS, load_session
from .workout import PROFILES, analyze_set, drift_free_velocity

TEMPLATE = Path(__file__).resolve().parent / "templates/live.html"


def movement(data, a, b, key):
    """What the wrist did from a to b, for counting by eye: height (cm) for lifts that travel,
    forearm angle (degrees) for curls and pushdowns. Returns (values at 12.5 Hz, unit)."""
    q = (data["t"] >= a - 6) & (data["t"] <= b + 6)
    t = data["t"][q]
    if PROFILES.get(key, PROFILES["auto"])["channel"] == "pos":
        v = drift_free_velocity(vertical_acceleration(data["acc"][q], data["grav"][q]), FS)
        y, unit = 100 * drift_free_velocity(v, FS), "height"          # the same step once more
    else:
        g = data["grav"][q]
        y, unit = np.degrees(np.arcsin(np.clip(g[:, 0] / np.linalg.norm(g, axis=1), -1, 1))), "angle"
    keep = (t >= a - 2) & (t <= b + 2)
    return y[keep][::2], float(t[keep][0]), unit


def build(sid, root=SESSIONS):
    warnings.filterwarnings("ignore")
    ids = _sessions(root)
    parts = {s: session_examples(s, root) for s in ids}
    model = model_from([parts[s] for s in ids if s != sid])
    data, rows = parts[sid][4], parts[sid][5]
    plan = sorted({r["label"] for r in rows})
    # what the watch face shows, every time it changes
    tr, status, speeds, last = LiveTracker(model, plan), [], [], None
    for t, a, g, w in zip(data["t"], data["acc"], data["grav"], data["gyro"]):
        for e in tr.push(t, a, g, w):
            if e["event"] == "speed":
                speeds.append([e["t"], e["n"], e["mean_velocity"]])
        s = tr.status
        now = (s["phase"], s["label"], s["reps"])
        if now != last:
            status.append([round(float(t), 1), {"rest": 0, "setup": 1, "set": 2}[now[0]],
                           plan.index(now[1]) if now[1] else -1, now[2]])
            last = now
    tr.finish()
    sc = {r["set"]: r for r in score(tr.sets, rows)["rows"]}
    sets = []
    for s in tr.sets:
        r = next((r for r in rows if min(r["t1"], s["t_end"]) > max(r["t0"], s["t_start"])), None)
        n = sum(s["bouts"])
        d = {"ex": plan.index(s["label"]), "n": n, "a": s["t_start"], "b": s["t_end"], "rest": s["rest_s"],
             "tempo": round(float(np.median(s["tempo_s"])), 1), "loss": s["velocity_loss_pct"],
             "v": [x["mean_velocity"] if x and x["ok"] else None for x in s["rep_list"]],
             "kg": r and r["kg"], "log": r and r["reps"], "unsure": bool(r and r["reps_unsure"])}
        if r and sc[r["set"]]["rep_err"]:
            y, t0, unit = movement(data, s["t_start"], s["t_end"], r["key"])
            edge = np.r_[s["t_start"], s["t_start"] + np.cumsum(s["tempo_s"])]
            d["trace"] = {"y": [round(float(v), 1) for v in y], "t0": round(t0, 2), "unit": unit,
                          "edges": [round(float(e), 2) for e in edge]}
        sets.append(d)
    lifts = {}
    for s in ids:
        for r in parts[s][5]:
            if r["key"] in ("bench", "squat", "deadlift") and r["kg"] and not r["unsure"]:
                v = analyze_set(parts[s][4], r["t0"], r["t1"], r["key"]).get("mean_velocity")
                if v:
                    lifts.setdefault(r["key"], []).append([r["kg"], round(v, 3), s])
    meta = load_session(sid, root)[1]
    return {"date": sid, "title": meta.get("title"), "plan": plan, "status": status, "speeds": speeds, "sets": sets,
            "lifts": {k: {"sets": v, "r": round(float(np.corrcoef([x[0] for x in v], [x[1] for x in v])[0, 1]), 2)}
                      for k, v in lifts.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.livepage", description=__doc__.split("\n")[0])
    ap.add_argument("sid")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    d = json.dumps(build(a.sid), separators=(",", ":")).replace("</", "<\\/")
    Path(a.out).write_text(TEMPLATE.read_text().replace("/*DATA*/", d))
    print(a.out, f"{Path(a.out).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
