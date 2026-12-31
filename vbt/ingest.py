"""Turn a sensor recording plus a workout log into a session folder.

    data/sessions/<id>/
        log.json            normalised workout log (vbt.logs): title, start time, sets
        log_source.<ext>    the log exactly as it was shared (app export, CSV, typed notes, ...)
        sensor_25hz.csv.gz  canonical motion table (vbt.sensors), anti-aliased, 25 Hz
        head_25hz.csv.gz    the same from AirPods, on the same clock (only when recorded)
        meta.json           recording start (UTC + local tz), sensor description, source formats
        sets.json           set windows; "source": "auto" | "reviewed" | "manual"
        notes.json          optional per-session commentary for the report

Any sensor vbt.sensors can read and any log vbt.logs can parse works. 25 Hz
keeps everything the analysis uses (lifting motion is < 6 Hz) at ~1/10 of
the raw size, so every session can live in git and be re-analysed whenever
the algorithms improve.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from .sensors import (COLS, QUAT, load_sensor, load_headphone, extract_epoch_ns,
                      align_secondary_clock, describe)
from .logs import parse_log
from .io import load_watch_csv
from .head import FILE as HEAD_FILE, clock_check, covered

STORE_HZ = 25.0
ORIENT = ["orientX", "orientY", "orientZ"]


MOTION = ["accelerationX", "accelerationY", "accelerationZ", "rotationRateX", "rotationRateY", "rotationRateZ"]


def find_gaps(t, min_gap_s=1.0):
    """Holes in a recording (the device stopped sampling): [(start_s, end_s), ...]."""
    t = np.sort(np.asarray(t, float))
    dt = np.diff(t)
    if not len(dt):
        return []
    thr = max(min_gap_s, 20 * float(np.median(dt)))
    return [(float(t[i]), float(t[i + 1])) for i in np.flatnonzero(dt > thr)]


def coverage(t, gaps):
    span = float(np.max(t) - np.min(t)) or 1.0
    lost = sum(b - a for a, b in gaps)
    return {"recorded_pct": round(100 * (1 - lost / span), 1), "n_gaps": len(gaps),
            "gaps": [[round(a, 2), round(b, 2)] for a, b in gaps]}


def downsample(df, fs=STORE_HZ):
    """Anti-alias (8 Hz low-pass) and resample canonical columns onto a uniform grid.

    Gaps where the device stopped sampling are never bridged with invented motion:
    each recorded stretch is filtered on its own, motion (acceleration, rotation rate) is
    zero inside a gap, orientation is held, and a ``valid`` column (1/0) marks the gap
    samples. Gap-free recordings come out exactly as before (no ``valid`` column).
    """
    t = df["seconds_elapsed"].to_numpy(float)
    order = np.argsort(t)
    t = t[order]
    fs_in = 1.0 / np.median(np.diff(t))
    gaps = find_gaps(t)
    cuts = np.searchsorted(t, [b for _, b in gaps])       # first index of each new stretch
    segs = np.split(np.arange(len(t)), cuts)
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    cols = COLS + [c for c in ORIENT + QUAT if c in df.columns]
    df = df.copy()
    if all(c in df.columns for c in QUAT):
        # q and -q are the same attitude: make the sign continuous before filtering
        q = df[QUAT].to_numpy(float)[order]
        flip = np.cumsum(np.r_[False, np.einsum("ij,ij->i", q[1:], q[:-1]) < 0]) % 2 == 1
        q[flip] *= -1
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        df[QUAT] = q[inv]
    out = {"seconds_elapsed": tu}
    if fs_in > 2.5 * fs:
        b, a = butter(4, min(8.0, 0.4 * fs) / (fs_in / 2), "low")
        filt = lambda x: filtfilt(b, a, x)  # noqa: E731
    else:
        filt = lambda x: x  # noqa: E731   source already slow: just interpolate
    for c in cols:
        x = df[c].to_numpy(float)[order]
        y = np.concatenate([filt(x[s]) if len(s) > 30 else x[s] for s in segs])
        out[c] = np.interp(tu, t, y)
    if gaps:
        valid = np.ones(len(tu), bool)
        for a, b in gaps:
            valid[(tu > a) & (tu < b)] = False
        for c in MOTION:
            if c in out:
                out[c] = np.where(valid, out[c], 0.0)
        out["valid"] = valid.astype(int)
    for trip in (["gravityX", "gravityY", "gravityZ"], ORIENT, QUAT):
        if trip[0] in out:
            g = np.column_stack([out[c] for c in trip])
            g /= np.linalg.norm(g, axis=1, keepdims=True)      # keep unit vectors unit
            for i, c in enumerate(trip):
                out[c] = g[:, i]
    return pd.DataFrame(out), fs_in


def add_head(d, head_df, head_info, head_ns, watch_df, watch_info, watch_ns, separate=True):
    """Store AirPods motion (from load_headphone) in session folder d, on the watch's clock.
    Returns its meta.json entry."""
    df, sync = align_secondary_clock(watch_df, watch_info, watch_ns, head_df, head_info, head_ns, separate)
    raw_t = df["seconds_elapsed"].to_numpy(float)
    small, rate = downsample(df)
    small.to_csv(d / HEAD_FILE, index=False, float_format="%.5f", compression="gzip")
    watch, head = (load_watch_csv(d / f, keep_clock=True) for f in ("sensor_25hz.csv.gz", HEAD_FILE))
    out = {"file": head_info["file"], "accel_unit": head_info["accel_unit"], "n_samples": int(len(df)),
           "earbuds": head_info.get("headphone_locations"), "sync": sync, "raw_rate_hz": round(rate, 2),
           "workout_pct": round(100 * covered(head, watch["t"][0], watch["t"][-1]), 1),
           "coverage": coverage(raw_t, find_gaps(raw_t))}
    chk = clock_check(watch, head)
    if chk:
        out["clock_check"] = {"lag_s": chk[0], "corr": chk[1]}
    print(f"AirPods: {out['raw_rate_hz']:g} Hz, {out['workout_pct']:g}% of the workout"
          + (f", clock check {chk[0]:+.1f} s (correlation {chk[1]:.2f})" if chk else ""))
    if chk and abs(chk[0]) > 1.0 and chk[1] > 0.3:
        print("  WARNING: the watch and AirPods clocks may disagree; compare them before trusting AirPods counts")
    return out


def ingest(sensor_src, log_src, root="data/sessions", session_id=None, overwrite=False,
           log_format="auto", sensor_format="auto", accel_convention=None, placement=None,
           units=None, supersets=None, airpods_src=None):
    """Create/refresh a session folder. Returns its Path.

    log_src: path to the log file, or the log text itself.
    airpods_src: separate AirPods recording; by default they are looked for in sensor_src.
    supersets: [["Exercise A", "Exercise B"], ...] done alternating (see pipeline.logged_sets).
    """
    p = Path(str(log_src)) if len(str(log_src)) < 4096 and "\n" not in str(log_src) else None
    df, sinfo = load_sensor(sensor_src, sensor_format, accel_convention, placement)
    head = None
    if sinfo.get("format") == "sensorlogger-headphone":
        if placement != "head":         # usually a forgotten switch, and most lifts need the wrist
            raise ValueError("this recording has AirPods motion but no watch motion. Turn on Wrist Motion too, "
                             "pass the watch recording as --sensor and this one as --airpods, or use "
                             "--placement head to go on with AirPods alone")
    else:
        got = load_headphone(airpods_src or sensor_src, accel_convention if airpods_src else None)
        head = got if got[0] is not None else None
        if airpods_src and head is None:
            raise ValueError(f"no AirPods motion (Headphone CSV) in {airpods_src}")
        _, prim_ns = extract_epoch_ns(sensor_src, "WristMotion.csv", "Accelerometer.csv",
                                      "TotalAcceleration.csv") if head else (None, None)
    start_utc = None
    if sinfo.get("start_epoch_ms"):
        start_utc = datetime.fromtimestamp(sinfo["start_epoch_ms"] / 1000, tz=timezone.utc)
    if p is not None and p.exists() and p.suffix.lower() == ".xlsx":
        from .portability import import_workouts_file, pick_workout_for_date
        imp = import_workouts_file(p, fmt="auto", default_unit=units or "kg")
        target = start_utc.strftime("%Y-%m-%d") if start_utc else session_id
        wk = pick_workout_for_date(imp["workouts"], target)
        if wk is None:
            raise ValueError(f"no workouts found in {p}")
        sets = [{"exercise": s["exercise"], "kg": s["kg"], "reps": s["reps"], "rpe": s.get("rpe"),
                 "warmup": bool(s.get("warmup")), "set": s.get("set")} for s in wk["sets"]]
        info = {"source": "motra-xlsx", "title": wk.get("title"), "start_local": wk.get("start_local")}
        log_text, log_ext = json.dumps(wk, indent=1, ensure_ascii=False), ".motra.json"
    elif p is not None and p.exists():
        log_text, log_ext = p.read_text(), p.suffix or ".txt"
        sets, info = parse_log(log_text, log_format, units)
    else:
        log_text, log_ext = str(log_src), ".txt"
        sets, info = parse_log(log_text, log_format, units)
    if info.get("start_utc") and sinfo.get("timezone"):
        # exact log start (Hevy API) in UTC -> local time of the recording's timezone
        try:
            from zoneinfo import ZoneInfo
            info["start_local"] = datetime.fromisoformat(info["start_utc"]).astimezone(
                ZoneInfo(sinfo["timezone"])).replace(tzinfo=None).isoformat()
        except Exception:
            pass
    when = datetime.fromisoformat(info["start_local"]) if info.get("start_local") else None
    sid = session_id or (when.strftime("%Y-%m-%d") if when else
                         start_utc.strftime("%Y-%m-%d") if start_utc else datetime.now().strftime("%Y-%m-%d"))
    d = Path(root) / sid
    if d.exists() and not overwrite and (d / "sensor_25hz.csv.gz").exists():
        raise FileExistsError(f"{d} exists (pass overwrite=True or another session_id)")
    d.mkdir(parents=True, exist_ok=True)
    small, fs_in = downsample(df)
    small.to_csv(d / "sensor_25hz.csv.gz", index=False, float_format="%.5f", compression="gzip")
    (d / HEAD_FILE).unlink(missing_ok=True)             # overwrite=True must not keep an old one
    head_info = add_head(d, *head, df, sinfo, prim_ns, bool(airpods_src)) if head else None
    hr_summary = None
    try:
        from .sensors import load_heart_rate
        from .fatigue import compute_hr_zones
        hr_df = load_heart_rate(sensor_src)
        if hr_df is not None and len(hr_df):
            hr_df.to_csv(d / "heart_rate.csv.gz", index=False, float_format="%.3f", compression="gzip")
            hr_summary = compute_hr_zones(hr_df)
    except Exception:
        hr_summary = None
    (d / f"log_source{log_ext}").write_text(log_text)
    if supersets:                       # --superset overrides what the log says
        info["supersets"] = [list(g) for g in supersets]
    if info.get("supersets"):
        print("supersets:", "; ".join(" + ".join(g) for g in info["supersets"]))
    (d / "log.json").write_text(json.dumps({**info, "sets": sets}, indent=1, ensure_ascii=False))
    meta = {"session_id": sid, "title": info.get("title"), "log_source": info["source"],
            "log_start_local": info.get("start_local"),
            "sensor": describe(sinfo), "sensor_info": {k: v for k, v in sinfo.items() if k != "start_epoch_ms"},
            "device": sinfo.get("device"), "timezone": sinfo.get("timezone") or None,
            "start_utc": start_utc.isoformat() if start_utc else None,
            "raw_rate_hz": round(fs_in, 2), "stored_rate_hz": STORE_HZ,
            "duration_s": round(float(small["seconds_elapsed"].iloc[-1] - small["seconds_elapsed"].iloc[0]), 1),
            "first_sample_s": round(float(small["seconds_elapsed"].iloc[0]), 3),
            "coverage": coverage(df["seconds_elapsed"].to_numpy(float),
                                 find_gaps(df["seconds_elapsed"].to_numpy(float))),
            "n_raw_samples": int(len(df)), "source": Path(str(sensor_src)).name}
    if head_info:
        meta["head"] = head_info
        meta["sensor"] += " + AirPods"
    if hr_summary:
        meta["hr"] = hr_summary
    if start_utc and when and meta["timezone"]:
        try:
            from zoneinfo import ZoneInfo
            start = start_utc.astimezone(ZoneInfo(meta["timezone"]))
            meta["start_local"] = start.isoformat()
            if "T" in info["start_local"]:                  # the log gave a time of day
                meta["log_minus_recording_s"] = round((when - start.replace(tzinfo=None)) / timedelta(seconds=1))
        except Exception:
            pass
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return d


def add_airpods(sid, airpods_src, root="data/sessions", accel_convention=None):
    """Attach an AirPods recording to a workout that is already stored. Returns its folder."""
    d = Path(root) / sid
    if not (d / "sensor_25hz.csv.gz").exists():
        raise FileNotFoundError(f"{d / 'sensor_25hz.csv.gz'} not found")
    meta = json.loads((d / "meta.json").read_text())
    if not meta.get("start_utc"):
        raise ValueError(f"{sid} has no start time: can't line up separate AirPods")
    head = load_headphone(airpods_src, accel_convention)
    if head[0] is None:
        raise ValueError(f"no AirPods motion (Headphone CSV) in {airpods_src}")
    watch = pd.read_csv(d / "sensor_25hz.csv.gz")
    start_ms = datetime.fromisoformat(meta["start_utc"]).timestamp() * 1000
    watch_ns = start_ms * 1e6 + watch["seconds_elapsed"].to_numpy(float) * 1e9
    meta["head"] = add_head(d, *head, watch, {"start_epoch_ms": start_ms}, watch_ns)
    if "AirPods" not in meta.get("sensor", ""):
        meta["sensor"] = f"{meta.get('sensor') or 'Watch'} + AirPods"
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return d
