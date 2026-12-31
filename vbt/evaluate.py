"""Benchmark the algorithms against every human-checked session.

    python -m vbt.evaluate            # print the scoreboard
    python -m vbt.evaluate --record   # also append it to data/eval/history.jsonl

Ground truth = sessions whose sets.json source is "manual" or "reviewed".
Metrics (each session evaluated with models trained on the *other* sessions):

* detection: share of logged sets placed in the right window, mean IoU;
* robustness: the same with (a) one logged set removed (a set done but not
  logged) and (b) a fake machine set inserted (logged but invisible);
* rep counts: |auto-window count - truth-window count|, and the share of sets
  whose verdict vs. the logged count is match/ambiguous; count_exact: sets counted
  exactly as logged in their checked window, with the generic rep signals;
* sensor only (the end goal): log hidden, personal knowledge from the other
  sessions only -> sets found, named, reps exact, "fully right" share. With a
  single checked session it falls back to same-day leave-one-set-out (flagged);
* classifier: leave-one-session-out accuracy over logged exercise names
  (needs >= 2 sessions sharing exercises).

Record a line after every algorithm change; the history shows whether a
change helped on *all* sessions, not just the one being looked at.
"""
import argparse
import json
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .io import is_excluded

from .align import detect_sets, evaluate_alignment
from .workout import analyze_set, count_verdict, known_count, PROFILES, FEATURES
from . import library
from .pipeline import SESSIONS, load_session, logged_sets, TRUSTED, ROOT
from .infer import shadow_test
from . import fingerprint

EVAL = ROOT / "data/eval"


def trusted_sessions(root=SESSIONS):
    out = []
    for p in sorted(Path(root).glob("*/sets.json")):
        if json.loads(p.read_text()).get("source") in TRUSTED and not is_excluded(p.parent):
            out.append(p.parent.name)
    return out


def eval_session(sid, root=SESSIONS, stress=True):
    d, meta, log, data = load_session(sid, root)
    logged = logged_sets(log)
    truth = json.loads((d / "sets.json").read_text())["sets"]
    prior = library.exercise_model(library.load_rows(root, exclude=sid, min_source="trusted"))
    found, _ = detect_sets(data, logged, prior_model=prior)
    ev = evaluate_alignment(found, truth)
    count_diff, verdict_ok, exact = [], [], []
    placement = (meta.get("sensor_info") or {}).get("placement") or "wrist"
    prints = fingerprint.load(root, exclude=sid) if fingerprint.usable(data, placement) else None
    ch = fingerprint.channels(data) if prints else None
    for h, f, g in zip(logged, found, truth):
        if f["skipped"] or g.get("unsure") or g.get("skipped") or g.get("t_start") is None:
            continue
        a = analyze_set(data, g["t_start"], g["t_end"], h["exercise_key"], label=h["label"])
        b = analyze_set(data, f["t_start"], f["t_end"], h["exercise_key"], label=h["label"])
        count_diff.append(abs(a["rep_count"] - b["rep_count"]))
        if g.get("reps_unsure"):
            continue                     # logged count not trusted: no verdict against it
        prof = PROFILES.get(h["exercise_key"], PROFILES["auto"])
        if prints:
            a["edge_reps"] = fingerprint.edge_count(prints, ch, a["reps"], h["label"], h["exercise_key"])
        v = count_verdict(a["reps"], h["reps"], prof["bouts"], known_count(a))[0] if a["reps"] else "watch fewer"
        verdict_ok.append(v in ("match", "ambiguous"))
        exact.append(v == "match")
    res = {"session": sid, "n_sets": ev["n_scored"], "n_logged": len(logged),
           "not_recorded_ok": ev["not_recorded_ok"], "prior_model": prior is not None,
           "recall": round(ev["recall"], 3), "mean_iou": round(ev["mean_iou"], 3),
           "missed": [r["set"] for r in ev["rows"] if not r["found"]],
           "rep_count_mae": round(float(np.mean(count_diff)), 3) if count_diff else None,
           "verdict_consistent": round(float(np.mean(verdict_ok)), 3) if verdict_ok else None,
           # sets whose count equals the log (per leg on one-sided lifts), checked windows
           "count_exact": int(sum(exact)), "count_n": len(exact)}
    if stress and len(logged) > 3:
        k = len(logged) // 3            # a set done but not logged
        lg = [s for i, s in enumerate(logged) if i != k]
        tr = [s for i, s in enumerate(truth) if i != k]
        f2, _ = detect_sets(data, lg, prior_model=prior)
        res["recall_unlogged_set"] = round(evaluate_alignment(f2, tr)["recall"], 3)
        j = len(logged) // 2            # a logged set the watch can't see
        fake = {"exercise": "Leg Extension (Machine)", "label": "Leg Extension (Machine)",
                "exercise_key": "machine", "reps": 12, "kg": 40.0, "rpe": None, "warmup": False}
        lg = logged[:j] + [fake] + logged[j:]
        f3, _ = detect_sets(data, lg, prior_model=prior)
        res["recall_invisible_set"] = round(evaluate_alignment(f3[:j] + f3[j + 1:], truth)["recall"], 3)
        res["invisible_set_skipped"] = bool(f3[j]["skipped"])
    sh = shadow_test(d, data, logged, truth, root, (meta.get("sensor_info") or {}).get("placement", "wrist"))
    res["sensor_only"] = {k: v for k, v in sh.items() if k not in ("rows", "unmatched")}
    return res


def eval_classifier(root=SESSIONS):
    rows = library.load_rows(root, min_source="trusted")
    sessions = sorted({r["session"] for r in rows})
    if len(sessions) < 2:
        return {"note": "needs >= 2 analysed sessions", "n_sessions": len(sessions)}
    hits, n = 0, 0
    per = {}
    for sid in sessions:
        model = library.exercise_model([r for r in rows if r["session"] != sid])
        if model is None:
            continue
        test = [r for r in rows if r["session"] == sid and r["label"] in model.labels
                and None not in r["features"]]
        ok = 0
        for r in test:
            lp = model.log_prob(r["features"])
            ok += max(lp, key=lp.get) == r["label"]
        per[sid] = {"n": len(test), "acc": round(ok / len(test), 3) if test else None}
        hits += ok
        n += len(test)
    return {"n_sessions": len(sessions), "n_test_sets": n,
            "acc": round(hits / n, 3) if n else None, "per_session": per}


def _eval_one(sid, root, stress):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    return eval_session(sid, root, stress)


def scoreboard(root=SESSIONS, stress=True, jobs=1):
    """Score every checked workout. jobs > 1 scores workouts in parallel processes:
    eval_session only reads files, so the result is identical to a serial run."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from .personal import refresh_evidence
    refresh_evidence(root)          # learned knowledge must come from the code being scored
    fingerprint.refresh(root)
    ids = trusted_sessions(root)
    jobs = max(1, min(jobs, len(ids)))
    if jobs == 1:
        ses = [eval_session(s, root, stress) for s in ids]
    else:
        import multiprocessing as mp
        from functools import partial
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(jobs) as pool:
            ses = pool.map(partial(_eval_one, root=root, stress=stress), ids)
    tot = sum(s["n_sets"] for s in ses) or 1
    agg = {"recall": round(sum(s["recall"] * s["n_sets"] for s in ses) / tot, 3) if ses else None,
           "mean_iou": round(sum(s["mean_iou"] * s["n_sets"] for s in ses) / tot, 3) if ses else None}
    so = [s["sensor_only"] for s in ses if s.get("sensor_only", {}).get("n_sets")]
    n = sum(x["n_sets"] for x in so) or 1
    # readiness and exact reps only over sets whose logged count is trusted (reps_unsure)
    nr = sum(x.get("n_reps_checked", x["n_sets"]) for x in so) or 1
    sensor_only = {"fully_right_pct": round(100 * sum(x["fully_right"] for x in so) / nr, 1) if so else None,
                   "found_pct": round(100 * sum(x["found"] for x in so) / n, 1) if so else None,
                   "named_pct": round(100 * sum(x["named"] for x in so) / n, 1) if so else None,
                   "reps_exact_pct": round(100 * sum(x["reps_exact"] for x in so) / nr, 1) if so else None,
                   "n_sets": sum(x["n_sets"] for x in so),
                   "n_reps_checked": sum(x.get("n_reps_checked", x["n_sets"]) for x in so),
                   "false_sets": sum(x["false_sets"] or 0 for x in so),
                   "modes": sorted({x["mode"] for x in so})}
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
        # code under test that isn't committed yet: say so, don't credit the parent commit
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "vbt"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        if dirty:
            commit += "+uncommitted"
    except Exception:
        commit = None
    return {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit,
            "n_trusted_sessions": len(ses), "detection": agg, "sensor_only": sensor_only, "sessions": ses,
            "classifier_loso": eval_classifier(root)}


FIRST_LOOK_KEYS = ("n_sets", "n_reps_checked", "found", "named", "reps_exact", "fully_right", "readiness_pct")


def _scored_before(history):
    """Sessions that appear in any scoreboard line already in history.jsonl."""
    seen = set()
    if Path(history).exists():
        for line in Path(history).read_text().splitlines():
            if line.strip():
                seen.update(s["session"] for s in json.loads(line).get("sessions", []))
    return seen


def update_first_look(sb, path=None, scored_before=()):
    """Keep each workout's FIRST recorded sensor-only score: the closest thing to how the
    system will do on your next workout, because no fix had been tuned on it yet.

    Written once per session, on its first `--record` as a checked workout; later runs
    never overwrite it. A session already in an earlier scoreboard line (`scored_before`) is
    skipped: it was scored, and possibly tuned on, before first looks existed (Nov 1).
    That is only a true first look if the scoreboard is recorded right
    after review and before any fix (working agreement, step 3 before step 4).
    """
    path = Path(path or EVAL / "first_look.json")
    fl = json.loads(path.read_text()) if path.exists() else {}
    for s in sb["sessions"]:
        so = s.get("sensor_only") or {}
        if s["session"] in fl or s["session"] in scored_before or not so.get("n_sets"):
            continue
        fl[s["session"]] = {"commit": sb["commit"], "when": sb["when"], "mode": so.get("mode"),
                            **{k: so.get(k, so["n_sets"] if k == "n_reps_checked" else None)
                               for k in FIRST_LOOK_KEYS}}
    path.write_text(json.dumps(fl, indent=1))
    return fl


SESSION_KEYS = ("recall", "mean_iou", "rep_count_mae", "verdict_consistent", "count_exact")
SO_KEYS = ("found", "named", "reps_exact", "fully_right", "readiness_pct")


def compare(sb, ref):
    """Compact table: this scoreboard vs a reference line (the last recorded one), per
    workout, with every change marked. Lower is better only for rep_count_mae."""
    def cell(new, old, lower_better=False):
        if new is None:
            return "-"
        if old is None or new == old:
            return f"{new}"
        better = (new < old) if lower_better else (new > old)
        return f"{old}->{new} {'+' if better else 'WORSE'}"
    refs = {s["session"]: s for s in (ref or {}).get("sessions", [])}
    lines = [f"vs {ref.get('commit')} ({ref.get('when')})" if ref else "no recorded line to compare with"]
    so, ro = sb.get("sensor_only") or {}, (ref or {}).get("sensor_only") or {}
    lines.append("ALL      readiness " + cell(so.get("fully_right_pct"), ro.get("fully_right_pct"))
                 + " | reps exact " + cell(so.get("reps_exact_pct"), ro.get("reps_exact_pct"))
                 + " | recall " + cell(sb["detection"].get("recall"), (ref or {}).get("detection", {}).get("recall"))
                 + " | IoU " + cell(sb["detection"].get("mean_iou"), (ref or {}).get("detection", {}).get("mean_iou")))
    worse = []
    for s in sb["sessions"]:
        r = refs.get(s["session"], {})
        cells = [f"{k} {cell(s.get(k), r.get(k), k == 'rep_count_mae')}" for k in SESSION_KEYS]
        sso, rso = s.get("sensor_only") or {}, r.get("sensor_only") or {}
        cells += [f"{k} {cell(sso.get(k), rso.get(k))}" for k in SO_KEYS]
        lines.append(f"{s['session']}  " + " | ".join(cells))
        worse += [f"{s['session']} {c.split()[0]}" for c in cells if c.endswith("WORSE")]
    lines.append("worse on: " + (", ".join(worse) if worse else "nothing"))
    return "\n".join(lines)


def last_recorded(path=None):
    path = Path(path or EVAL / "history.jsonl")
    if not path.exists():
        return None
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    return json.loads(lines[-1]) if lines else None


def main(argv=None):
    import os
    ap = argparse.ArgumentParser(prog="python -m vbt.evaluate")
    ap.add_argument("--record", action="store_true", help="append to data/eval/history.jsonl")
    ap.add_argument("--quick", "--no-stress", dest="quick", action="store_true",
                    help="skip the two stress tests (~3x faster) for trying ideas; not recordable")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1,
                    help="workouts scored in parallel (default: all CPUs)")
    ap.add_argument("--json", action="store_true", help="print the full scoreboard as JSON")
    a = ap.parse_args(argv)
    if a.record and a.quick:
        ap.error("--record needs the full run (stress tests included), so history stays comparable")
    ref = last_recorded()
    sb = scoreboard(stress=not a.quick, jobs=a.jobs)
    print(json.dumps(sb, indent=1) if a.json else compare(sb, ref))
    if a.record:
        EVAL.mkdir(parents=True, exist_ok=True)
        before = _scored_before(EVAL / "history.jsonl")
        with open(EVAL / "history.jsonl", "a") as f:
            f.write(json.dumps(sb) + "\n")
        (EVAL / "latest.json").write_text(json.dumps(sb, indent=1))
        update_first_look(sb, scored_before=before)


if __name__ == "__main__":
    main()
