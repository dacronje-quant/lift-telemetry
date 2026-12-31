"""One workout in, one report out.

    python -m vbt.pipeline new --sensor recording.zip --log workout.txt
    python -m vbt.pipeline run 2026-11-01            # re-analyse an existing session
    python -m vbt.pipeline run --all                 # after an algorithm change
    python -m vbt.pipeline review 2026-11-01 out.png # rep-marker grid for a human check

Steps for a session folder (see vbt.ingest):
1. set windows: sets.json if a human checked them ("manual"/"reviewed"),
   otherwise log-guided detection (vbt.align) with an exercise model
   trained on all *other* sessions, saved as source "auto";
2. per-set reps, velocity, tempo, verdict vs. the logged count;
3. session-level summary, motion signatures, classifier checks,
   load-velocity, history from the library, auto-generated findings;
4. analysis.json (compact, feeds the library) + reports/<id>.html.
"""
import argparse
import json
import os
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from .io import load_watch_csv, is_excluded
from .logs import parse_log
from .core import vertical_acceleration
from .head_motion import has_head, head_features, head_tilt_series, upright_reference
from .workout import (PROFILES, FEATURES, FEATURE_GROUPS, analyze_set, set_features,
                      loso_classify, exercise_key, count_verdict, resample, _lp, canonical_name, position)
from . import workout as W
from .align import detect_sets, evaluate_alignment
from .loadvelocity import estimate_1rm
from . import library
from . import personal
from . import fingerprint
from . import head as H
from .infer import shadow_test
from .fatigue import compute_failure_score, analyze_form, set_hr_stats

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
REPORTS = ROOT / "reports"
TEMPLATE = Path(__file__).resolve().parent / "templates/report.html"
TRUSTED = ("manual", "reviewed")
LOG_NAMES = {"hevy": "Hevy log", "hevy-api": "Hevy log", "strong": "Strong log",
             "motra-xlsx": "Motra log", "motra-csv": "Motra log",
             "csv": "workout log", "text": "workout notes", "json": "workout log"}


def kg(x):
    return f"{x:g}"


def R(x, n=3):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return round(x, n) if np.isfinite(x) else None


KEY_CODES = {"bench": "BP", "deadlift": "DL", "rdl": "RDL", "squat": "SQ", "ohp": "OHP", "bss": "BSS",
             "lunge": "LUN", "hipthrust": "HT", "pulldown": "PD", "row": "ROW", "pushdown": "PUSH",
             "curl": "CURL", "lateral": "LAT", "extension": "EXT", "fly": "FLY"}


def short_code(name, taken, key=None):
    """'Bench Press (Barbell)' -> 'BP'; unique within the session."""
    if key in KEY_CODES and KEY_CODES[key] not in taken:
        return KEY_CODES[key]
    base = re.sub(r"\(.*?\)", "", name)
    words = [w for w in re.findall(r"[A-Za-z]+", base) if w.lower() not in ("the", "with", "and")]
    code = "".join(w[0] for w in words[:3]).upper() or "EX"
    if len(code) == 1:
        code = words[0][:3].upper()
    c, n = code, 2
    while c in taken:
        c, n = f"{code}{n}", n + 1
    return c


def report_title(title_line):
    """The workout's name from a log's title line, skipping dates and stats.

    'Sunday — Full Body C | Enhanced Comeback W1–2' -> 'Full Body C';
    'FULL BODY A — Sat 7 Nov 2026 — 1h 06m, 468 kcal' -> 'Full Body A'.
    """
    parts = [p.strip() for p in re.split(r"\s+[—–|-]\s+|\s*\|\s*", title_line or "") if p.strip()]
    day = r"(mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?"

    def is_name(p):
        low = p.lower()
        if re.fullmatch(day, low) or re.match(day + r",?\s+\d", low) or re.search(r"\d{4}", low):
            return False                                   # weekday / date
        return not re.search(r"\d+\s*(h|m|min|kcal|cal|sets?|reps?|kg|lbs?)\b", low)   # stats
    name = next((p for p in parts if is_name(p)), parts[0] if parts else "")
    if name.isupper():
        name = name.title()
    return name[:48]


def logged_sets(log):
    """Logged sets in the order they were done. log: dict from log.json (or raw text).

    Logs list sets exercise by exercise; a superset (log["supersets"]: [["A", "B"], ...])
    was done alternating, so its exercises' sets are interleaved A1 B1 A2 B2 ... at the
    position of the group's first set. Each set keeps "log_index" (1-based, log order).
    """
    sets = [dict(s) for s in log["sets"]] if isinstance(log, dict) else parse_log(log)[0]
    for i, s in enumerate(sets):
        s["exercise_key"] = exercise_key(s["exercise"])
        s["label"] = s["exercise"]
        s["canon"] = canonical_name(s["exercise"])       # cross-session identity (data/aliases.json)
        s["log_index"] = i + 1
    for group in (log.get("supersets") or []) if isinstance(log, dict) else []:
        names = [g.strip().lower() for g in group]
        member = [k for k, s in enumerate(sets) if s["exercise"].strip().lower() in names]
        if len(member) < 2:
            continue
        queues = [[sets[k] for k in member if sets[k]["exercise"].strip().lower() == nm] for nm in names]
        inter = []
        while any(queues):
            for q in queues:
                if q:
                    inter.append(q.pop(0))
        rest = [s for k, s in enumerate(sets) if k not in member]
        at = sum(1 for k in range(member[0]) if k not in member)
        sets = rest[:at] + inter + rest[at:]
    return sets


def load_session(sid, root=SESSIONS):
    d = Path(root) / sid
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    if (d / "log.json").exists():
        log = json.loads((d / "log.json").read_text())
    else:                                   # sessions ingested before vbt.logs existed
        text = next(d.glob("hevy.txt"), None) or next(d.glob("log_source.*"))
        sets, info = parse_log(text.read_text())
        log = {**info, "sets": sets}
    data = load_watch_csv(d / "sensor_25hz.csv.gz", keep_clock=True)
    if (d / H.FILE).exists():
        data["head"] = load_watch_csv(d / H.FILE, keep_clock=True)     # AirPods, same clock
    return d, meta, log, data


def windows_for(d, data, logged, sid, redetect=False, root=SESSIONS, benchmark=True, placement="wrist"):
    """(windows used for analysis, automatic detection result or None).

    Human-checked windows ("manual"/"reviewed") always win; with benchmark=True
    the detector still runs so the report can show how close it got.
    """
    f = d / "sets.json"
    existing = json.loads(f.read_text()) if f.exists() else None
    if existing and existing.get("source") in TRUSTED and not redetect and not benchmark:
        return existing, None
    prior = library.exercise_model(library.load_rows(root, exclude=sid, min_source="trusted"))
    found, _ = detect_sets(data, logged, prior_model=prior, placement=placement)
    rec = {"source": "auto", "clock": "Sensor Logger seconds_elapsed",
           "detector": "vbt.align.detect_sets", "prior_model": prior is not None,
           "sets": [{"log_index": h["log_index"], **{k: v for k, v in a.items() if k != "window"}}
                    for h, a in zip(logged, found)]}
    if not existing or existing.get("source") not in TRUSTED:
        f.write_text(json.dumps(rec, indent=1))
    return (existing if existing and existing.get("source") in TRUSTED else rec), rec


def _count_range(data, t0, t1, key, placement="wrist", profile=None):
    counts = []
    orig = W.find_turnarounds
    try:
        for rp in (0.25, 0.35, 0.45):
            W.find_turnarounds = lambda *a, _rp=rp, **k: orig(*a, **{**k, "rel_prom": _rp})
            counts.append(analyze_set(data, t0, t1, key, placement=placement, profile=profile)["rep_count"])
    finally:
        W.find_turnarounds = orig
    return [min(counts), max(counts)]


def load_session_hr(d):
    """Return (t_array, bpm_array) from heart_rate.csv.gz if saved, else None."""
    p = Path(d) / "heart_rate.csv.gz"
    if not p.exists():
        return None
    try:
        import pandas as pd
        df = pd.read_csv(p)
        if "seconds_elapsed" in df.columns and "bpm" in df.columns and len(df):
            return df["seconds_elapsed"].to_numpy(float), df["bpm"].to_numpy(float)
    except Exception:
        pass
    return None


def analyze_sets(data, logged, wins, groups, placement="wrist", hr=None, prints=None, earned={}):
    """prints: vbt.fingerprint.Library of OTHER workouts, or None.
    earned: {exercise: method} whose count AirPods (data["head"]) may set, see vbt.head."""
    head = data.get("head")
    sets, rep_rows = [], []
    ch = fingerprint.channels(data) if prints and fingerprint.usable(data, placement) else None
    for i, (h, w) in enumerate(zip(logged, wins["sets"])):
        g = groups[h["label"]]
        prof = PROFILES.get(g["key"], PROFILES["auto"])
        base = {"i": i + 1, "log_index": h.get("log_index", i + 1), "unsure": bool(w.get("unsure")),
                "reps_unsure": bool(w.get("reps_unsure")),
                "ex": g["id"], "label": h["label"], "key": g["key"],
                "kg": h["kg"], "logged_reps": h["reps"], "rpe": h["rpe"], "warmup": h["warmup"],
                "per_unit": prof["bouts"] > 1}
        if w.get("skipped") or w.get("t_start") is None:
            flag = "not recorded" if w.get("not_recorded") else "unconfirmed" if w.get("unsure") else "not seen"
            sets.append({**base, "skipped": True, "reps": [], "features": None, "note": w.get("note"),
                         "flag": flag, "delta": None, "sensor_reps": 0})
            continue
        t0, t1 = w["t_start"], w["t_end"]
        res = analyze_set(data, t0, t1, g["key"], placement=placement, profile=h.get("profile"), label=h["label"])
        reps = res["reps"]
        edge = fingerprint.edge_range(prints, ch, reps, h["label"], g["key"]) if ch is not None else None
        inside = reps[edge[0]:edge[1]] if edge else reps       # without unrack / re-rack
        res["edge_range"] = edge
        res["edge_reps"] = len(inside) if edge else None
        known = W.known_count(res)
        watch_reps = sensor_reps = W.counted_reps(res, prof["bouts"]) if reps else 0
        hd = H.analyze(head, t0, t1, g["key"], h["label"], watch_reps) if head is not None else None
        if hd:
            hd["trimmed"] = H.trim(data, res, t0, t1, g["key"], watch_reps) if prof["bouts"] == 1 else None
            if res.get("source_sensor") == "head":          # the watch saw nothing to count
                hd.update(only=True, count=watch_reps, agrees=None)
            way = earned.get(canonical_name(h["label"]))
            if way and hd[way] and reps and prof["bouts"] == 1:
                known = sensor_reps = hd[way]
                hd["used"] = way
        flag, delta, bouts, bouts_clean = count_verdict(reps, h["reps"], prof["bouts"], known) if reps \
            else ("watch fewer", h["reps"], [0], [0])
        if w.get("reps_unsure") and flag in ("watch fewer", "watch more"):
            flag = "log unsure"          # the user isn't sure of the logged count: no verdict
        span = (reps[0]["t_start"], reps[-1]["t_end"]) if reps else (t0, t1)
        if reps and sum(r["ok"] for r in reps) * 2 < len(reps):
            # most cycles implausible: the reps weren't isolated (e.g. very slow pulls below
            # the position filter band), so a velocity here would be a made-up number
            res = {**res, "mean_velocity": None, "best_mean_velocity": None, "velocity_loss_pct": None}
        # lifting speed of every rep that can be trusted, for vbt.exercises (speed over time)
        real = fingerprint.real_reps(prints, ch, reps, h["label"]) if ch is not None else [r for r in reps if r["ok"]]
        speeds = [R(r["mean_velocity"], 3) for r in real] if len(real) >= 2 and 2 * len(real) >= len(reps) else []
        # what the set looks like, for recognising it on other days: reps only, no re-rack
        feats = set_features(data, *((inside[0]["t_start"], inside[-1]["t_end"]) if inside else span))
        hr_stats = set_hr_stats(hr[0], hr[1], span[0], span[1]) if hr is not None else None
        failure = compute_failure_score(reps, g["key"], res.get("velocity_loss_pct"), hr_stats) if reps else None
        form = analyze_form(reps) if reps else None
        d = resample(data, t0 - 4, t1 + 4, 25.0, pad=0)
        gh = d["grav"] / np.linalg.norm(d["grav"], axis=1, keepdims=True)
        gy = d.get("gyro", np.zeros_like(gh))
        pos = np.interp(d["t"], res["t"], res["pos"])
        a_f = np.interp(d["t"], res["t"], res["a_up"])
        trace = {"t0": R(d["t"][0], 2), "dt": 0.04,
                 "pos": [R(x * 100, 1) for x in pos], "a": [R(x, 2) for x in a_f],
                 "gx": [R(x, 3) for x in gh[:, 0]], "gy": [R(x, 3) for x in gh[:, 1]],
                 "gz": [R(x, 3) for x in gh[:, 2]],
                 "wx": [R(x, 2) for x in gy[:, 0]], "wy": [R(x, 2) for x in gy[:, 1]],
                 "wz": [R(x, 2) for x in gy[:, 2]]}
        if has_head(data, t0, t1):
            hf = head_features(data, *span)
            if hf is not None:
                hd.update(posture=hf["posture"], tilt_deg=R(hf["head_tilt_deg"], 1),
                          tilt_range_deg=R(hf["head_tilt_range_deg"], 1), travel_cm=R(hf["head_rom_cm"], 1),
                          wrist_corr=R(hf["head_wrist_corr"], 2))
            hw = resample(head, t0 - 4, t1 + 4, 25.0, pad=0)
            h_pos = position(vertical_acceleration(hw["acc"], hw["grav"]), 25.0)
            h_tilt = head_tilt_series(hw, upright_reference(head))
            trace["hpos"] = [R(x * 100, 1) for x in np.interp(d["t"], hw["t"], h_pos)]
            trace["htilt"] = [R(x, 1) for x in np.interp(d["t"], hw["t"], h_tilt)]
        s = {**base, "skipped": False, "window": [t0, t1], "span": [R(span[0], 2), R(span[1], 2)],
             "auto_score": w.get("score"), "channel": res.get("channel"),
             "sensor_reps": sensor_reps, **({"watch_reps": watch_reps, "head": hd} if hd else {}),
             "clean_reps": sum(r["ok"] for r in reps), "cycles": len(reps),
             "floor_reps": res.get("floor_reps"), "edge_reps": res.get("edge_reps"),
             "sensor_range": _count_range(data, t0, t1, g["key"], placement, h.get("profile")),
             "profile_source": "personal" if h.get("profile") else "generic",
             "bouts": bouts, "bouts_clean": bouts_clean, "flag": flag, "delta": delta,
             "mean_velocity": R(res.get("mean_velocity")), "best_velocity": R(res.get("best_mean_velocity")),
             "velocity_loss_pct": R(res.get("velocity_loss_pct"), 1), "rep_speeds": speeds,
             "failure": failure, "form": form, "hr": hr_stats,
             "tut_s": R(res.get("tut_s"), 1),
             "con_s": R(sum(r["concentric_s"] for r in reps), 1),
             "ecc_s": R(sum(r["eccentric_s"] for r in reps), 1),
             "features": {k: R(v, 4) for k, v in feats.items()},
             "reps": [{k: (R(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in reps],
             "trace": trace}
        sets.append(s)
        for r in reps:
            if r["t_end"] - r["t_start"] > 0.8:
                rf = set_features(data, r["t_start"], r["t_end"])
                rep_rows.append((i, h["label"], [rf[k] for k in FEATURES]))
    return sets, rep_rows


def timeline(data, bin_s=0.48):
    t = data["t"]
    fs = 25.0
    d = resample(data, t[0], t[-1], fs, pad=0)
    a = vertical_acceleration(d["acc"], d["grav"])
    den = _lp(a, fs, 2.0)
    gh = d["grav"] / np.linalg.norm(d["grav"], axis=1, keepdims=True)
    B = int(round(bin_s * fs))
    nb = len(a) // B
    rs = lambda x: x[:nb * B].reshape(nb, B, *x.shape[1:])  # noqa: E731
    gb = rs(gh).mean(1)
    return {"t0": R(d["t"][0], 2), "dt": B / fs,
            "lo": [R(x, 2) for x in rs(a).min(1)], "hi": [R(x, 2) for x in rs(a).max(1)],
            "den": [R(x, 3) for x in rs(den).mean(1)],
            "gx": [R(x, 2) for x in gb[:, 0]], "gy": [R(x, 2) for x in gb[:, 1]],
            "gz": [R(x, 2) for x in gb[:, 2]]}


def signatures(sets, groups, N=60):
    sig = {}
    for g in groups.values():
        chans = {k: [] for k in ("pos", "gx", "gy", "gz", "wx", "wy", "wz")}
        rep_s = []
        for s in sets:
            if s["ex"] != g["id"] or s["skipped"]:
                continue
            tr = s["trace"]
            tt = tr["t0"] + np.arange(len(tr["pos"])) * tr["dt"]
            for r in s["reps"]:
                if not r["ok"]:
                    continue
                q = np.linspace(r["t_start"], r["t_end"], N)
                rep_s.append(r["rep_s"])
                for k in chans:
                    y = np.interp(q, tt, np.array(tr[k], float))
                    chans[k].append(y - y[0] if k == "pos" else y)
        if not chans["pos"]:
            continue
        sig[g["id"]] = {k: {"mean": [R(x, 3) for x in np.mean(v, 0)], "sd": [R(x, 3) for x in np.std(v, 0)]}
                        for k, v in chans.items()}
        sig[g["id"]].update(n_reps=len(chans["pos"]), rep_s=R(np.median(rep_s), 2))
    return sig


def classifier_block(sets, rep_rows, sid, root):
    seen = [s for s in sets if not s["skipped"]]
    y = np.array([s["ex"] for s in seen])
    X = np.nan_to_num(np.array([[s["features"][k] for k in FEATURES] for s in seen], float))
    out = {"features": FEATURES, "groups": FEATURE_GROUPS, "set_level": {}, "rep_level": {},
           "set_index": [s["i"] for s in seen], "labels": y.tolist()}
    from collections import Counter
    cnt = Counter(y)
    usable = [c for c, n in cnt.items() if n >= 2]
    out["within_ok"] = len(usable) >= 2
    if out["within_ok"]:
        for gname, cols in [("all", FEATURES), *FEATURE_GROUPS.items()]:
            idx = [FEATURES.index(c) for c in cols]
            for m in ("centroid", "knn"):
                pred, acc = loso_classify(X[:, idx], y, method=m)
                out["set_level"][f"{gname}|{m}"] = {"acc": R(acc), "pred": pred.tolist()}
        try:
            from sklearn.ensemble import RandomForestClassifier
            pred = []
            for i in range(len(y)):
                tr = np.arange(len(y)) != i
                pred.append(RandomForestClassifier(300, random_state=0).fit(X[tr], y[tr]).predict(X[i:i + 1])[0])
            out["set_level"]["all|rf"] = {"acc": R(np.mean(np.array(pred) == y)), "pred": list(pred)}
            imp = RandomForestClassifier(500, random_state=0).fit(X, y).feature_importances_
            out["rf_importance"] = {k: R(v, 4) for k, v in zip(FEATURES, imp)}
        except ImportError:
            pass
        if rep_rows:
            lab2id = {s["label"]: s["ex"] for s in seen}
            Xr = np.nan_to_num(np.array([r[2] for r in rep_rows], float))
            yr = np.array([lab2id[r[1]] for r in rep_rows])
            gr = np.array([r[0] for r in rep_rows])
            pred = np.empty(len(yr), dtype=object)
            for gi in np.unique(gr):
                tr, te = gr != gi, gr == gi
                mu, sd = Xr[tr].mean(0), Xr[tr].std(0) + 1e-9
                Z, z = (Xr[tr] - mu) / sd, (Xr[te] - mu) / sd
                labs = np.unique(yr[tr])
                cents = np.array([Z[yr[tr] == c].mean(0) for c in labs])
                pred[te] = labs[np.argmin(((z[:, None, :] - cents[None]) ** 2).sum(2), 1)]
            votes = {gi: Counter(pred[gr == gi]).most_common(1)[0][0] for gi in np.unique(gr)}
            truth = {i: s["ex"] for i, s in enumerate(sets)}
            out["rep_level"] = {"acc": R((pred == yr).mean()), "n": int(len(yr)),
                                "set_vote_acc": R(np.mean([votes[gi] == truth[gi] for gi in votes]))}
    if len(X) >= 3:
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        pc = Z @ Vt[:2].T
        out["pca"] = {"xy": [[R(a, 3), R(b, 3)] for a, b in pc],
                      "var": [R(v, 3) for v in (S ** 2 / (S ** 2).sum())[:2]]}
    # cross-session: model trained only on other sessions
    rows = library.load_rows(root, exclude=sid, min_source="trusted")
    model = library.exercise_model(rows)
    if model is not None:
        known = [s for s in seen if canonical_name(s["label"]) in model.labels]
        preds = []
        for s in known:
            lp = model.log_prob([s["features"][k] for k in FEATURES])
            preds.append(max(lp, key=lp.get))
        out["cross_session"] = {
            "n_sessions": len({r["session"] for r in rows}), "n_train_sets": len(rows),
            "n_test": len(known), "acc": R(np.mean([p == canonical_name(s["label"]) for p, s in zip(preds, known)])) if known else None,
            "unknown_labels": sorted({canonical_name(s["label"]) for s in seen} - set(model.labels))}
    return out


def load_velocity(sets, groups, hist):
    lv = {}
    for g in groups.values():
        prof = PROFILES.get(g["key"], PROFILES["auto"])
        rows = [s for s in sets if s["ex"] == g["id"] and not s["skipped"] and s.get("best_velocity")]
        if prof.get("mvt") is None or len({s["kg"] for s in rows}) < 3:
            continue
        loads = [s["kg"] for s in rows]
        best = [s["best_velocity"] for s in rows]
        mean = [s["mean_velocity"] for s in rows]
        fb = estimate_1rm(loads, best, mvt=prof["mvt"])
        fm = estimate_1rm(loads, mean, mvt=prof["mvt"])
        usable = fb["slope"] < 0 and fb["r2"] > 0.8 and fb["e1rm"] < 3 * max(loads)
        top = max(rows, key=lambda s: (s["kg"], -(s.get("rpe") or 10)))
        epley = None
        if top.get("rpe"):
            rir = 10 - top["rpe"]
            epley = top["kg"] * (1 + (top["logged_reps"] + rir) / 30)
        lv[g["id"]] = {"loads": loads, "best": best, "mean": mean, "usable": bool(usable),
                       "fit_best": {k: R(v, 4) for k, v in fb.items()},
                       "fit_mean": {k: R(v, 4) for k, v in fm.items()},
                       "epley_rpe": R(epley, 1), "epley_from": [top["kg"], top["logged_reps"], top.get("rpe")]}
    return lv


def summarize(sets, data):
    seen = [s for s in sets if not s["skipped"]]
    for a, b in zip(seen, seen[1:]):
        a["rest_after_s"] = R(b["span"][0] - a["span"][1], 1)
    if seen:
        seen[-1]["rest_after_s"] = None
    first, last = (seen[0]["span"][0], seen[-1]["span"][1]) if seen else (0, 0)
    per = lambda s: (s["bouts"] and len(s["bouts"])) if s["per_unit"] else 1  # noqa: E731
    rests = [s["rest_after_s"] for s in seen[:-1] if s.get("rest_after_s") is not None]
    tut = sum(s["tut_s"] or 0 for s in seen)
    flags = [s["flag"] for s in sets]
    fscores = [s["failure"]["score"] for s in seen if s.get("failure") and s["failure"].get("score") is not None]
    eff_reps = sum((s.get("failure") or {}).get("effective_reps") or 0 for s in seen)
    form_scores = [s["form"]["form_score"] for s in seen if s.get("form") and s["form"].get("form_score") is not None]
    return {"recording_s": R(data["t"][-1] - data["t"][0], 1), "n_sets": len(sets), "n_seen": len(seen),
            "n_exercises": len({s["ex"] for s in sets}),
            "first_rep_s": first, "last_rep_s": last, "work_span_min": R((last - first) / 60, 1),
            "logged_reps": int(sum(s["logged_reps"] for s in sets)),
            "sensor_reps": int(sum(s["sensor_reps"] for s in seen)),
            "sensor_reps_cmp": R(sum(s["sensor_reps"] / max(per(s), 1) for s in seen), 1),
            "tut_s": R(tut, 0), "work_density_pct": R(100 * tut / max(last - first, 1), 1),
            "volume_kg": R(sum((s["kg"] or 0) * s["logged_reps"] * (2 if s["per_unit"] else 1) for s in sets), 0),
            "median_rest_s": R(np.median(rests), 0) if rests else None,
            "avg_failure_score": R(np.mean(fscores), 0) if fscores else None,
            "total_effective_reps": int(eff_reps),
            "avg_form_score": R(np.mean(form_scores), 0) if form_scores else None,
            "n_match": flags.count("match"), "n_ambiguous": flags.count("ambiguous"),
            "n_fewer": flags.count("watch fewer"), "n_more": flags.count("watch more"),
            "n_not_seen": flags.count("not seen")}


def findings(out):
    """Plain-language observations computed from the numbers (no hand-written text)."""
    S, G, sm = out["sets"], out["exercises"], out["summary"]
    seen = [s for s in S if not s["skipped"]]
    f = {}
    c = []
    c.append(f"{sm['n_match']} of {sm['n_sets']} sets match the logged count exactly, and "
             f"{sm['n_ambiguous']} more fall between the clean and all-cycle counts.")
    fewer = [s for s in S if s["flag"] == "watch fewer"]
    more = [s for s in S if s["flag"] == "watch more"]
    if fewer:
        c.append(f"The sensor saw fewer reps than logged on {len(fewer)} set(s) "
                 f"({', '.join(f'#{s['i']} −{s['delta']}' for s in fewer)}). Usually a first rep blended "
                 "into setup or two fast reps merged; for one-arm work a wrist sensor only sees its own side.")
    if more:
        c.append(f"The sensor saw more on {len(more)} set(s) "
                 f"({', '.join(f'#{s['i']} +{s['delta']}' for s in more)}): worth a second look at the log.")
    if sm["n_not_seen"]:
        c.append(f"{sm['n_not_seen']} logged set(s) weren't found in the recording "
                 "(exercises where the sensor barely moves, or a set that was logged but not done).")
    alone = [f"#{s['i']}" for s in seen if (s.get("head") or {}).get("only")]
    if alone:
        c.append(f"Counted from AirPods, because the wrist stayed still: {', '.join(alone)}.")
    both = [s for s in seen if (s.get("head") or {}).get("count") is not None and not s["head"].get("only")]
    if both:
        differ = [f"#{s['i']} (watch {s['watch_reps']}, AirPods {s['head']['count']})"
                  for s in both if not s["head"]["agrees"]]
        c.append(f"AirPods and watch counted the same on {len(both) - len(differ)} of the {len(both)} "
                 "set(s) where both can count" + (f"; they differ on {', '.join(differ)}." if differ else "."))
    f["counts"] = c
    v = []
    for g in G.values():
        ss = [s for s in seen if s["ex"] == g["id"] and s.get("mean_velocity")]
        if len(ss) < 2:
            continue
        a, b = ss[0], ss[-1]
        ch = 100 * (b["mean_velocity"] - a["mean_velocity"]) / a["mean_velocity"]
        load = "same load" if a["kg"] == b["kg"] else f"{kg(a['kg'])}→{kg(b['kg'])} kg"
        rpe = (f", RPE {kg(a['rpe']) if a['rpe'] else '–'}→{kg(b['rpe']) if b['rpe'] else '–'}"
               if (a["rpe"] or b["rpe"]) else "")
        if abs(ch) >= 8:
            v.append(f"{g['name']}: mean velocity {a['mean_velocity']:.2f}→{b['mean_velocity']:.2f} m/s "
                     f"from first to last set ({ch:+.0f}%, {load}{rpe}).")
    f["velocity"] = v or ["Velocity held steady across sets of each exercise (changes under 8%)."]
    lvf = []
    for gid, L in out["load_velocity"].items():
        nm = G[gid]["name"]
        fb = L["fit_best"]
        if L["usable"]:
            t = f"{nm}: e1RM ≈ {fb['e1rm']:.0f} kg from {len(L['loads'])} loads (r² {fb['r2']:.2f})."
            if L["epley_rpe"]:
                t += f" The RPE route (Epley, {kg(L['epley_from'][0])} kg × {L['epley_from'][1]} @ RPE {kg(L['epley_from'][2])}) gives ≈{L['epley_rpe']:.0f} kg."
            lvf.append(t)
        else:
            lvf.append(f"{nm}: velocity didn't fall cleanly with load (r² {fb['r2']:.2f}), so no e1RM. "
                       "Add a heavier set pulled with maximal intent.")
    f["load_velocity"] = lvf
    return f


def build_html(out, path):
    tpl = TEMPLATE.read_text()
    data = json.dumps(out, separators=(",", ":")).replace("</", "<\\/")
    title = out["meta"].get("report_title") or "Workout Telemetry"
    html = tpl.replace("/*DATA*/", data).replace("{{TITLE}}", title)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path


def _write_atomic(path, text):
    """Write via a temp file + rename: parallel runs (`run --all --jobs`) read other
    sessions' analysis.json while it is being rewritten."""
    tmp = Path(path).with_suffix(Path(path).suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def run_many(ids, root=SESSIONS, redetect=False, jobs=1):
    """Run several sessions, `jobs` at a time. Evidence is refreshed once up front, so
    workers only write their own session's files; the learning page is built once."""
    personal.refresh_evidence(root)
    fingerprint.refresh(root)
    jobs = max(1, min(jobs, len(ids)))
    if jobs == 1:
        lines = []
        for sid in ids:
            run(sid, root, redetect, learning=False)
    else:
        import multiprocessing as mp
        from functools import partial
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(jobs) as pool:
            lines = pool.map(partial(_run_quiet, root=root, redetect=redetect), ids)
        for line in lines:
            print(line)
    if Path(root).resolve() == SESSIONS.resolve():
        from .learning import build as build_learning
        from .exercises import build as build_exercises
        print("learning page:", build_learning(root))
        print("exercise page:", build_exercises(root))
    return lines


def _run_quiet(sid, root, redetect):
    """Worker: analyse one session, return its one-line summary (not the large result)."""
    sm = run(sid, root, redetect, quiet=True, learning=False, refresh_prints=False)["summary"]
    return (f"{sid}: {sm['n_seen']}/{sm['n_sets']} sets seen, match {sm['n_match']} ambiguous "
            f"{sm['n_ambiguous']} fewer {sm['n_fewer']} more {sm['n_more']}")


def run(sid, root=SESSIONS, redetect=False, html=True, quiet=False, learning=True, refresh_prints=True):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    d, meta, log, data = load_session(sid, root)
    logged = logged_sets(log)
    placement = (meta.get("sensor_info") or {}).get("placement") or "wrist"
    # personal profiles learned from OTHER checked workouts (never from this one),
    # their evidence first brought up to date with the current code
    personal.refresh_evidence(root, exclude=sid)
    if refresh_prints:
        fingerprint.refresh(root)
    learned = personal.profiles(root, exclude=sid)
    for s in logged:
        if (personal.lookup(learned, s["label"]) or {}).get("profile"):
            s["profile"] = personal.lookup(learned, s["label"])["profile"]
    wins, auto = windows_for(d, data, logged, sid, redetect, root, placement=placement)
    excluded = is_excluded(d)
    if excluded:
        for f in ("evidence.json", "shadow.json"):          # nothing learned from / scored on it
            (d / f).unlink(missing_ok=True)
    elif wins.get("source") in TRUSTED and personal.evidence_is_stale(d):
        personal.build_evidence(d, data, logged, wins["sets"], placement)
    if len(wins["sets"]) != len(logged):
        raise ValueError(f"{sid}: sets.json has {len(wins['sets'])} sets, the workout log has {len(logged)}")
    # exercise groups in order of first appearance -> colour slot, short code
    groups, taken = {}, set()
    for h in logged:
        if h["label"] not in groups:
            code = short_code(h["label"], taken, h["exercise_key"])
            taken.add(code)
            groups[h["label"]] = {"id": code, "name": re.sub(r"\s*\(.*?\)", "", h["label"]).strip() or h["label"],
                                  "label": h["label"], "key": h["exercise_key"], "slot": len(groups) + 1,
                                  "visible": PROFILES.get(h["exercise_key"], PROFILES["auto"]).get("visible", True)}
    sets, rep_rows = analyze_sets(data, logged, wins, groups, placement, hr=load_session_hr(d),
                                  prints=fingerprint.load(root, exclude=sid),
                                  earned=H.earned(root, exclude=sid))
    exercises = {g["id"]: g for g in groups.values()}
    summary = summarize(sets, data)
    when = None
    try:
        from zoneinfo import ZoneInfo
        when = datetime.fromisoformat(meta["start_utc"]).astimezone(ZoneInfo(meta.get("timezone") or "UTC"))
    except Exception:
        pass
    title_line = log.get("title") or meta.get("title") or sid
    m = {"session_id": sid, "title": title_line,
         "report_title": report_title(title_line) or sid,
         "date": sid[:10], "device": meta.get("device"), "timezone": meta.get("timezone"),
         "start_local": when.isoformat() if when else None,
         "start_local_s": (when.hour * 3600 + when.minute * 60 + when.second + when.microsecond / 1e6)
                          if when else None,
         "clock0_s": R(meta.get("first_sample_s", data["t"][0]), 3),
         "raw_rate_hz": meta.get("raw_rate_hz"), "n_raw_samples": meta.get("n_raw_samples"),
         "log_minus_recording_s": meta.get("log_minus_recording_s", meta.get("hevy_minus_recording_s")),
         "log_source": LOG_NAMES.get(log.get("source") or meta.get("log_source"), "workout log"),
         "sensor": meta.get("sensor") or "Apple Watch via Sensor Logger, wrist placement",
         "placement": (meta.get("sensor_info") or {}).get("placement", "wrist"),
         "gravity": (meta.get("sensor_info") or {}).get("gravity", "device"),
         "windows_source": wins.get("source"), "coverage": meta.get("coverage"),
         "supersets": log.get("supersets"), "hr": meta.get("hr"), "head": meta.get("head")}
    out = {"meta": m, "summary": summary, "exercises": exercises, "sets": sets,
           "timeline": timeline(data), "signatures": signatures(sets, groups),
           "classifier": classifier_block(sets, rep_rows, sid, root)}
    rows = library.load_rows(root, exclude=sid)
    out["load_velocity"] = load_velocity(sets, groups, rows)
    hist = library.history(rows + [{"session": sid, "date": m["date"], "label": s["label"], "kg": s["kg"],
                                    "reps": s["logged_reps"], "best_velocity": s.get("best_velocity")}
                                   for s in sets if not s["skipped"]])
    out["history"] = {lab: v for lab, v in hist.items() if len(v) >= 2}
    det = {"source": wins.get("source")}
    if auto is not None and wins.get("source") in TRUSTED:
        ev = evaluate_alignment(auto["sets"], wins["sets"])
        det.update(auto=auto["sets"], recall=R(ev["recall"]), mean_iou=R(ev["mean_iou"]),
                   rows=ev["rows"])
    elif wins.get("source") == "auto":
        det.update(auto=wins["sets"])
    out["detection"] = det
    # sensor-only shadow test: log hidden, knowledge from other workouts only
    if not excluded:
        sh = shadow_test(d, data, logged, wins["sets"], root, placement)
        sh["reference"] = "checked windows" if wins.get("source") in TRUSTED else "automatic windows (unchecked)"
        # learning lives on its own page (vbt.learning), not in the workout report
        _write_atomic(d / "shadow.json", json.dumps(sh, indent=0))
    notes = d / "notes.json"
    out["notes"] = json.loads(notes.read_text()) if notes.exists() else {}
    out["findings"] = findings(out)
    # compact copy for the library (no traces)
    compact = {"session_id": sid, "date": m["date"], "windows_source": wins.get("source"),
               "summary": summary,
               "shadow": ({k: v for k, v in sh.items() if k not in ("rows", "unmatched")} if not excluded else None),
               "excluded_from_learning": excluded,
               "sets": [{k: v for k, v in s.items() if k not in ("trace", "reps")} for s in sets]}
    _write_atomic(d / "analysis.json", json.dumps(compact, indent=0))
    if html:
        p = build_html(out, REPORTS / f"{sid}.html")
        if not quiet:
            print("report:", p, p.stat().st_size // 1024, "KB")
        if learning and Path(root).resolve() == SESSIONS.resolve():
            from .learning import build as build_learning
            lp = build_learning(root)
            from .exercises import build as build_exercises
            build_exercises(root)
            if not quiet:
                print("learning page:", lp)
    if not quiet:
        print(f"{sid}: {summary['n_seen']}/{summary['n_sets']} sets seen, windows={wins.get('source')}, "
              f"match {summary['n_match']} ambiguous {summary['n_ambiguous']} "
              f"fewer {summary['n_fewer']} more {summary['n_more']}")
    return out


def review_png(sid, path, root=SESSIONS):
    """Grid of every set with rep markers, for a quick human check of windows and counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = json.loads((Path(root) / sid / "analysis.json").read_text())
    out = run(sid, root, html=False, quiet=True)
    S = out["sets"]
    n = len(S)
    cols = 2
    rows = (n + 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(24, 2.6 * rows), squeeze=False)
    ax = ax.T.ravel()
    for k, s in enumerate(S):
        x = ax[k]
        hd_txt = f" | head {s['head']['posture']} {s['head']['travel_cm']:.0f}cm" if (s.get("head") or {}).get("posture") else ""
        x.set_title(f"#{s['i']} {s['label']} {s['kg']}kg x{s['logged_reps']} | sensed {s['sensor_reps']} "
                    f"clean {s.get('clean_reps')}" + (f" floor {s['floor_reps']}" if s.get("floor_reps") is not None else "")
                    + (f" airpods {s['head']['count']}" if (s.get("head") or {}).get("count") else "")
                    + f" {s['flag']}{hd_txt}", loc="left", fontsize=9)
        if s["skipped"]:
            continue
        tr = s["trace"]
        tt = tr["t0"] + np.arange(len(tr["pos"])) * tr["dt"]
        x.plot(tt, tr["pos"], "k", lw=1)
        if tr.get("hpos"):
            x.plot(tt, tr["hpos"], "c--", lw=0.9, alpha=0.85)
        x.plot(tt, np.array(tr["gx"]) * 20, "r", lw=.6)
        for r in s["reps"]:
            x.axvline(r["t_turn"], c="b" if r["ok"] else "orange")
            x.axvspan(r["t_start"], r["t_end"], color=f"C{r['n'] % 2}", alpha=.12)
        x.set_ylim(-45, 45)
    fig.tight_layout()
    fig.savefig(path, dpi=45)
    plt.close(fig)
    return path, a.get("windows_source")


def overview_png(sid, path, root=SESSIONS, row_s=600.0):
    """Whole session, 10 min per row: wrist orientation (gravity x/y/z), motion energy,
    sharp vertical impacts (a bar touching the floor), the current set windows (log
    numbers) and the sensor-only guesses. Where windows and guesses disagree is where
    to look first. (2026-11-22: deadlift sets were found by their floor impacts and
    the pulldown/pushdown superset by the arm-overhead pose, both only visible here.)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d, meta, log, data = load_session(sid, root)
    t = data["t"]
    g = data["grav"] / np.linalg.norm(data["grav"], axis=1, keepdims=True)
    a_up = vertical_acceleration(data["acc"], data["grav"])
    energy = np.convolve(np.linalg.norm(data["acc"], axis=1), np.ones(25) / 25, "same")
    jolt = np.abs(np.diff(a_up, prepend=a_up[0]))
    imp = np.flatnonzero(jolt > 20 * np.median(jolt) + 1e-9)    # the sharpest ~1%
    logged = logged_sets(log)
    wins = json.loads((d / "sets.json").read_text())["sets"]
    sh = json.loads((d / "shadow.json").read_text()) if (d / "shadow.json").exists() else {}
    guesses = [r for r in sh.get("rows", []) if r.get("found")] + sh.get("unmatched", [])
    ht, htilt = (data["head"]["t"], head_tilt_series(data["head"]) / 90.0) if has_head(data) else (None, None)
    rows = int(np.ceil((t[-1] - t[0]) / row_s))
    fig, axs = plt.subplots(rows, 1, figsize=(24, 2.8 * rows), squeeze=False)
    for r, ax in enumerate(axs[:, 0]):
        a0, a1 = t[0] + r * row_s, t[0] + (r + 1) * row_s
        m = (t >= a0) & (t < a1)
        for i, c in enumerate("rgb"):
            ax.plot(t[m], g[m, i], c, lw=.6)
        if ht is not None:
            hm = (ht >= a0) & (ht < a1)
            if np.any(hm):
                ax.plot(ht[hm], htilt[hm], "c", lw=.8, alpha=.75)
        ax.plot(t[m], energy[m] / (energy.max() + 1e-9) * 2 - 1, "k", lw=.5, alpha=.5)
        k = imp[(t[imp] >= a0) & (t[imp] < a1)]
        ax.plot(t[k], np.full(len(k), -1.08), "|", c="purple", ms=6)
        for h, w in zip(logged, wins):
            if w.get("t_start") is None or w["t_end"] < a0 or w["t_start"] > a1:
                continue
            ax.axvspan(w["t_start"], w["t_end"], color="C0", alpha=.15)
            ax.text(w["t_start"], 1.02, f"{h['log_index']} {h['exercise'][:14]}", fontsize=8)
        for x in guesses:
            if x.get("t_start") is None or x["t_end"] < a0 or x["t_start"] > a1:
                continue
            ax.plot([x["t_start"], x["t_end"]], [-1.18, -1.18], c="orange", lw=3)
            ax.text(x["t_start"], -1.32, str(x.get("guess") or "?")[:16], fontsize=7, color="darkorange")
        ax.set_xlim(a0, a1)
        ax.set_ylim(-1.4, 1.15)
        ax.set_xticks(np.arange(a0, a1 + 1, 30))
        ax.grid(alpha=.2)
    axs[0, 0].set_title(f"{sid}: gravity x (red) y (green) z (blue), motion (grey), impacts (purple), "
                        "set windows (blue, log number), sensor-only guesses (orange)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="ingest a sensor recording + a workout log, then run")
    n.add_argument("--sensor", required=True,
                   help="zip, folder or CSV: Sensor Logger (watch/phone) or any IMU CSV")
    n.add_argument("--airpods", "--headphone", dest="airpods", help="AirPods recording, when it isn't inside --sensor "
                   "(phone and watch recorded separately)")
    n.add_argument("--log", "--hevy", dest="log", required=True,
                   help="workout log file: Hevy share text, Strong CSV, any CSV, typed notes or JSON")
    n.add_argument("--log-format", default="auto", choices=["auto", "hevy", "strong", "csv", "text", "json"])
    n.add_argument("--units", choices=["kg", "lb"], help="unit for weights written without one")
    n.add_argument("--sensor-format", default="auto",
                   choices=["auto", "sensorlogger-watch", "sensorlogger-headphone", "sensorlogger-phone", "imu-csv"])
    n.add_argument("--accel-convention", choices=["gravity", "specific_force"],
                   help="raw accel sign: 'gravity' (Apple: -1 g up at rest) or 'specific_force' "
                        "(Android/most IMUs: +1 g up). Default from the source, else specific_force")
    n.add_argument("--placement", choices=["wrist", "head", "bar", "hand", "other"],
                   help="where the sensor was worn (default: wrist for watches, head for AirPods)")
    n.add_argument("--id", help="session id (default: the log's date)")
    n.add_argument("--superset", action="append", default=[], metavar="'A + B'",
                   help="exercises done as a superset (alternating sets); repeatable")
    n.add_argument("--overwrite", action="store_true")
    ah = sub.add_parser("add-airpods", aliases=["add-headphone"], help="attach an AirPods recording to a stored workout")
    ah.add_argument("sid")
    ah.add_argument("--airpods", "--headphone", dest="airpods", required=True, help="zip, folder or Headphone.csv")
    ah.add_argument("--accel-convention", choices=["gravity", "specific_force"])
    r = sub.add_parser("run", help="(re)analyse session(s)")
    r.add_argument("sid", nargs="?")
    r.add_argument("--all", action="store_true")
    r.add_argument("--redetect", action="store_true", help="ignore auto windows and detect again")
    r.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1,
                   help="sessions analysed in parallel with --all (default: all CPUs)")
    v = sub.add_parser("review", help="PNG with rep markers per set")
    v.add_argument("sid")
    v.add_argument("png")
    z = sub.add_parser("zoom", help="close-up PNG of time spans with the set windows (see vbt.zoom)")
    z.add_argument("sid")
    z.add_argument("png")
    z.add_argument("spans", nargs="+", metavar="START:END", help="recording seconds, e.g. 3720:3760")
    a = ap.parse_args(argv)
    if a.cmd == "zoom":
        from .zoom import zoom_png, parse_span
        print("zoom:", zoom_png(a.sid, a.png, [parse_span(x) for x in a.spans]))
    elif a.cmd == "new":
        from .ingest import ingest
        d = ingest(a.sensor, a.log, SESSIONS, a.id, a.overwrite, a.log_format, a.sensor_format,
                   a.accel_convention, a.placement, a.units,
                   [[x.strip() for x in g.split("+") if x.strip()] for g in a.superset], a.airpods)
        print("session:", d)
        run(d.name)
    elif a.cmd in ("add-airpods", "add-headphone"):
        from .ingest import add_airpods
        add_airpods(a.sid, a.airpods, SESSIONS, a.accel_convention)
        run(a.sid)
    elif a.cmd == "run":
        ids = sorted(p.name for p in SESSIONS.iterdir() if (p / "sensor_25hz.csv.gz").exists()) \
            if a.all else [a.sid]
        if a.all:
            run_many(ids, redetect=a.redetect, jobs=a.jobs)
        else:
            run(a.sid, redetect=a.redetect)
    elif a.cmd == "review":
        p, src = review_png(a.sid, a.png)
        print("review grid:", p, "windows:", src)
        ov = Path(a.png).with_name(Path(a.png).stem + "_overview.png")
        print("session overview:", overview_png(a.sid, ov))


if __name__ == "__main__":
    sys.exit(main())
