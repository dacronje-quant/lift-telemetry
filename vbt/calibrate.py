"""'Map Once' calibration: teach the system a custom exercise from one counted set.

The user performs one set, says what it was and how many reps it had. Every rep
signal (wrist height, gravity on each sensor axis, first principal component of
acceleration + rotation) is tried with both rest points. The one whose rep count
fits best is stored with the set's motion prototype.

    python -m vbt.calibrate add 2026-11-29 1520 1562 "Landmine Press" 10 --muscles shoulders,chest
    python -m vbt.calibrate list
    python -m vbt.calibrate remove "Landmine Press"

Entries live in data/calibrated_exercises.json, keyed by exercise name. One set is
weak evidence: ten signal/rest combinations are tried against a single number, so a
match can be luck. Calibrated entries are therefore kept apart from the evidence of
checked workouts (vbt.personal) and must not enter benchmark scores.
"""
import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .core import vertical_acceleration
from .workout import (FEATURES, PROFILES, RepMetrics, _bp, _lp, _rep_velocity, analyze_set,
                      exercise_key, find_turnarounds, rep_shape, resample, set_features,
                      split_bouts)

DEFAULT_CAL_PATH = Path(__file__).resolve().parents[1] / "data/calibrated_exercises.json"
CHANNELS = ("pos", "gx", "gy", "gz", "pca1")
RESTS = ("top", "bottom")
PCA_BAND_HZ = (0.15, 2.5)
TEMPLATE_POINTS = 64
MIN_REPS = 3             # find_turnarounds needs a chain of at least 3
MIN_WINDOW_S = 4.0
MIN_COVERAGE = 0.9       # share of the window that must be real (not gap-filled) motion
MARGIN_S = 10.0          # context kept around the window (filters pad by 4 s)


# ------------------------------------------------------------------ storage
def load_calibrated(path=DEFAULT_CAL_PATH):
    """{exercise name: entry}. A missing file is an empty library; a damaged one raises,
    so that a later save can never silently wipe it."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(entries, dict):
        raise ValueError(f"{path} must hold a JSON object of exercises")
    return entries


def _save(entries, path):
    """Write via a temp file + rename, so a crash never leaves half a library."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(entries, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _find_name(entries, name):
    """The stored spelling of `name` (case-insensitive), or None."""
    want = name.strip().lower()
    return next((k for k in entries if k.strip().lower() == want), None)


def remove_calibrated(name, path=DEFAULT_CAL_PATH):
    """Delete one entry (case-insensitive). Returns True when something was removed."""
    entries = load_calibrated(path)
    stored = _find_name(entries, name)
    if stored is None:
        return False
    del entries[stored]
    _save(entries, path)
    return True


# ------------------------------------------------------------------ signals
def pca1_signal(d, fs, ref=None, mask=None):
    """First principal component of band-passed, standardised [acc, gyro].

    d:    uniformly sampled dict with acc and optional gyro (N x 3 each).
    ref:  6 loadings from an earlier call. A principal component has no natural sign;
          the result is flipped to agree with ref, so "top" and "bottom" keep their
          meaning between sets. Without ref the largest loading is made positive.
    mask: samples the statistics are fitted on (the set, without its padding).
    Returns (signal, loadings), always 6 loadings, the gyro ones 0 without a gyro.
    """
    parts = [d["acc"]] + ([d["gyro"]] if d.get("gyro") is not None else [])
    X = _bp(np.column_stack(parts), fs, *PCA_BAND_HZ)
    core = X[mask] if mask is not None and np.sum(mask) >= 10 else X
    mu, sd = core.mean(0), core.std(0)
    live = sd > 1e-6                       # a dead axis carries noise only: leave it out
    scale = np.where(live, sd, 1.0)
    Z = np.where(live, (X - mu) / scale, 0.0)
    Zc = np.where(live, (core - mu) / scale, 0.0)
    _, vecs = np.linalg.eigh(Zc.T @ Zc / len(Zc))
    axis = vecs[:, -1]
    side = float(axis @ np.asarray(ref, float)[:len(axis)]) if ref is not None else 0.0
    if side == 0.0:
        side = float(axis[np.argmax(np.abs(axis))])
    if side < 0:
        axis = -axis
    loadings = np.zeros(6)
    loadings[:len(axis)] = axis
    return Z @ axis, loadings


def _motion_slice(data, t0, t1):
    """The motion channels around the window, with small holes interpolated.

    A missing or mostly empty gyro/orient channel is left out, which everything
    downstream handles; missing acc or grav raises. Other channels (hr, ...) are unused.
    """
    t = np.asarray(data["t"], float)
    i0, i1 = np.searchsorted(t, t0 - MARGIN_S, "left"), np.searchsorted(t, t1 + MARGIN_S, "right")
    ts = t[i0:i1]
    inside = (ts >= t0) & (ts <= t1)
    if inside.sum() < 20 or ts[inside][-1] - ts[inside][0] < MIN_COVERAGE * (t1 - t0):
        raise ValueError(f"window {t0:g}-{t1:g} s is not covered by the recording "
                         f"({t[0]:g}-{t[-1]:g} s)" if len(t) else "the recording is empty")
    valid = data.get("valid")
    if valid is not None and len(valid) == len(t):
        share = float(np.mean(np.asarray(valid, float)[i0:i1][inside] > 0))
        if share < MIN_COVERAGE:
            raise ValueError(f"only {share:.0%} of the window was recorded; use another set")
    out = {"t": ts}
    for k in ("acc", "grav", "gyro", "orient"):
        v = data.get(k)
        needed = k in ("acc", "grav")
        if v is None:
            if needed:
                raise ValueError(f"the recording has no {k} channel")
            continue
        v = np.array(np.asarray(v)[i0:i1], float)
        good = np.isfinite(v).all(1)
        if good[inside].mean() < MIN_COVERAGE:
            if needed:
                raise ValueError(f"the {k} channel is mostly missing in this window")
            continue
        if not good.all():
            for c in range(v.shape[1]):
                v[:, c] = np.interp(ts, ts[good], v[good, c])
        out[k] = v
    return out


def _analyze_pca1(data, t0, t1, prof, fs):
    """analyze_set's segmentation and kinematics, with pca1 as the rep signal."""
    d = resample(data, t0, t1, fs)
    t = d["t"]
    sig, loadings = pca1_signal(d, fs, mask=(t >= t0) & (t <= t1))
    turn_sign = -1 if prof["rest"] == "top" else 1
    turns = find_turnarounds(turn_sign * sig / (np.std(sig) + 1e-12), fs, bouts=prof["bouts"],
                             t0=t0, t1=t1, t=t)
    g_hat = d["grav"] / np.linalg.norm(d["grav"], axis=1, keepdims=True)
    a_f = _lp(vertical_acceleration(d["acc"], d["grav"]), fs, 6.0)
    per = float(np.median(np.diff(turns))) if len(turns) > 1 else 2.5 * fs
    rest_sig = -turn_sign * sig
    reps = []
    for i, k in enumerate(turns):
        lo = turns[i - 1] if i > 0 and k - turns[i - 1] < 1.8 * per else max(0, k - int(per))
        hi = turns[i + 1] if i + 1 < len(turns) and turns[i + 1] - k < 1.8 * per \
            else min(len(t) - 1, k + int(per))
        s = lo + int(np.argmax(rest_sig[lo:k + 1]))
        e = k + int(np.argmax(rest_sig[k:hi + 1]))
        if e - s < int(0.4 * fs):
            continue
        v, conc, ecc = _rep_velocity(a_f[s:e + 1], fs, prof["conc"])
        vc = np.abs(v[conc])
        gm = g_hat[s:e + 1].mean(0)
        ang = np.degrees(np.arccos(np.clip(g_hat[s:e + 1] @ gm / np.linalg.norm(gm), -1, 1)))
        reps.append(RepMetrics(
            n=len(reps) + 1, t_turn=float(t[k]), t_start=float(t[s]), t_end=float(t[e]),
            mean_velocity=float(vc.mean()), peak_velocity=float(vc.max()),
            rom=float(np.trapezoid(vc, dx=1 / fs)), concentric_s=len(vc) / fs,
            eccentric_s=ecc / fs, rep_s=float(e - s) / fs, rotation_deg=float(np.ptp(ang))))
    if len(reps) >= 3:
        rom = np.median([r.rom for r in reps])
        mv = np.median([r.mean_velocity for r in reps])
        for r in reps:
            r.ok = bool(0.5 * rom <= r.rom <= 1.8 * rom and r.mean_velocity >= 0.5 * mv)
    return {"t": t, "chan": sig, "reps": [asdict(r) for r in reps], "pca_axis": loadings}


# ------------------------------------------------------------------ choosing the signal
def _trial(data, t0, t1, channel, rest, base, key, placement, fs):
    # floor contacts are a separate counter for deadlifts; here the signal itself is judged
    prof = {**base, "channel": channel, "rest": rest, "floor": False}
    if channel == "pca1":
        res = _analyze_pca1(data, t0, t1, prof, fs)
    else:
        res = analyze_set(data, t0, t1, key, fs=fs, placement=placement, profile=prof)
    return {"channel": channel, "rest": rest, "t": res["t"], "chan": res["chan"],
            "reps": res["reps"], "pca_axis": res.get("pca_axis")}


def _count_miss(reps, target, bouts):
    """Reps off the stated count, worst side for one-sided work."""
    if not reps:
        return target
    return max(abs(len(u) - target) for u in split_bouts(reps, bouts))


def _tie_break(tr, t0, t1, base, known):
    """Lower is better; decides only between signals with the same count error.

    Regular rhythm and plausible reps count most. Small terms then prefer the rest
    point where the signal lingers (its turnarounds are the narrow side, so the signal
    is skewed towards them), what is already known about this type of lift, and the
    fixed signals over pca1, whose axis is refitted for every set.
    """
    reps = tr["reps"]
    cvs = []
    for u in split_bouts(reps, base["bouts"]):
        d = np.array([r["rep_s"] for r in u])
        cvs.append(float(d.std() / (d.mean() + 1e-9)))
    cost = float(np.mean(cvs)) + 1.0 - float(np.mean([r["ok"] for r in reps]))
    x = tr["chan"][(tr["t"] >= t0) & (tr["t"] <= t1)]
    x = (-1 if tr["rest"] == "top" else 1) * (x - x.mean()) / (x.std() + 1e-12)
    cost -= 0.1 * float(np.clip(np.mean(x ** 3), -1, 1))
    if known:
        cost -= 0.10 * (tr["channel"] == base["channel"]) + 0.15 * (tr["rest"] == base["rest"])
    return cost + 0.10 * (tr["channel"] == "pca1")


def _rep_template(t, chan, reps, n=TEMPLATE_POINTS):
    """Average rep of the chosen signal, rest point to rest point, zero mean, unit spread."""
    curves = []
    for r in reps:
        y = np.interp(np.linspace(r["t_start"], r["t_end"], n), t, chan)
        if y.std() > 1e-9:
            curves.append((y - y.mean()) / y.std())
    if not curves:
        return None
    m = np.mean(curves, 0)
    return [round(float(v), 4) for v in (m - m.mean()) / (m.std() + 1e-9)]


def dtw_distance(a, b, band=0.1):
    """Dynamic-time-warping distance between two 1-D curves (Sakoe-Chiba band).

    band: allowed warp as a share of the longer curve (widened to the length difference
    when needed, so a path always exists). Squared differences are summed along the best
    path, divided by len(a) + len(b), and square-rooted. 0 = identical. Curves are
    compared as given: normalise them first (dtw_template already is).
    Returns nan for empty or non-finite input.
    """
    a = np.asarray([] if a is None else a, float).ravel()
    b = np.asarray([] if b is None else b, float).ravel()
    n, m = len(a), len(b)
    if not n or not m or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    w = max(int(np.ceil(band * max(n, m))), abs(n - m), 1)
    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        cost = (a[i - 1] - b[lo - 1:hi]) ** 2
        above = np.minimum(prev[lo - 1:hi], prev[lo:hi + 1])     # diagonal or vertical step
        cur = np.full(m + 1, np.inf)
        left = np.inf
        for q in range(hi - lo + 1):
            left = cost[q] + min(above[q], left)
            cur[lo + q] = left
        prev = cur
    return float(np.sqrt(prev[m] / (n + m)))


def _muscle_list(muscles):
    if muscles is None:
        return []
    parts = muscles.split(",") if isinstance(muscles, str) else muscles
    return [str(p).strip() for p in parts if str(p).strip()]


def calibrate_from_window(data, t0, t1, name, reps, muscles=None, placement="wrist",
                          path=DEFAULT_CAL_PATH, *, conc=None, fs=50.0):
    """Learn exercise `name` from one set of `reps` reps in [t0, t1]; store and return it.

    data:    dict with t, acc, grav and optional gyro, as from vbt.io.load_watch_csv.
    reps:    true rep count, per side for one-sided lifts (split squat, lunge).
    muscles: list, or comma-separated string.
    conc:    +1 when the lifting phase moves the wrist up, -1 when down (pulldown-like).
             The sensor cannot tell lifting from lowering, so by default this comes from
             the exercise name when its type is known, and is +1 otherwise.

    An existing entry with the same name is replaced. Raises ValueError, storing
    nothing, when no signal counts within max(1, 20%) of `reps`.
    """
    name = (name or "").strip()
    t0, t1, target = float(t0), float(t1), int(reps)
    if not name:
        raise ValueError("the exercise needs a name")
    if target < MIN_REPS:
        raise ValueError(f"calibration needs a set of at least {MIN_REPS} reps")
    if not t1 - t0 >= MIN_WINDOW_S:
        raise ValueError(f"the window must be at least {MIN_WINDOW_S:g} s long")
    if conc not in (None, 1, -1):
        raise ValueError("conc must be +1 (up), -1 (down) or None")

    key = exercise_key(name)
    known = key != "auto"
    base = dict(PROFILES[key])
    conc_source = "given" if conc is not None else "exercise type" if known else "default"
    if conc is not None:
        base["conc"] = conc

    motion = _motion_slice(data, t0, t1)
    trials, ranked = {}, []
    for channel in CHANNELS:
        if placement == "bar" and channel in ("gx", "gy", "gz"):
            continue                       # a bar doesn't rotate with the forearm
        for rest in RESTS:
            tr = _trial(motion, t0, t1, channel, rest, base, key, placement, fs)
            err = _count_miss(tr["reps"], target, base["bouts"])
            trials[f"{channel}/{rest}"] = {"err": int(err), "n": len(tr["reps"])}
            if tr["reps"]:
                ranked.append((err, _tie_break(tr, t0, t1, base, known), len(ranked), tr))
    tolerance = max(1, round(0.2 * target))
    if not ranked or min(ranked)[0] > tolerance:
        counts = ", ".join(f"{c} {v['n']}" for c, v in trials.items())
        raise ValueError(f"no signal counts close to {target} reps ({counts}). "
                         "Check the window and the count, or repeat the set.")
    err, _, _, best = min(ranked)          # the unique index means dicts are never compared

    found = best["reps"]
    good = [r for r in found if r["ok"]] or found

    def med(k):
        return round(float(np.median([r[k] for r in good])), 3)

    feats = set_features(motion, found[0]["t_start"], found[-1]["t_end"])
    entry = {
        "name": name, "key": key, "placement": placement, "muscles": _muscle_list(muscles),
        "channel": best["channel"], "rest": best["rest"], "conc": int(base["conc"]),
        "conc_source": conc_source, "bouts": int(base["bouts"]),
        "pca_axis": (None if best["pca_axis"] is None
                     else [round(float(v), 5) for v in best["pca_axis"]]),
        "reps": target, "n_sensed": len(found), "n_clean": sum(r["ok"] for r in found),
        "count_err": int(err), "trials": trials,
        "rom_m": med("rom"), "rep_s": med("rep_s"), "rotation_deg": med("rotation_deg"),
        "mean_velocity": med("mean_velocity"), "has_gyro": "gyro" in motion,
        "features": {k: (round(float(v), 5) if np.isfinite(v) else None) for k, v in feats.items()},
        "rep_shape": rep_shape(motion, found),
        "dtw_template": _rep_template(best["t"], best["chan"], good),
        "window": [round(t0, 2), round(t1, 2)],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    entries = load_calibrated(path)
    old = _find_name(entries, name)
    if old is not None:
        del entries[old]
    entries[name] = entry
    _save(entries, path)
    return entry


# ------------------------------------------------------------------ use elsewhere
def calibrated_profile(entry):
    """A full analyze_set profile for a calibrated entry."""
    prof = {**PROFILES.get(entry["key"], PROFILES["auto"]), "channel": entry["channel"],
            "rest": entry["rest"], "conc": entry["conc"], "bouts": entry["bouts"]}
    if entry.get("pca_axis"):
        prof["pca_axis"] = entry["pca_axis"]
    return prof


def calibrated_rows(path=DEFAULT_CAL_PATH):
    """Entries as evidence rows, in the format vbt.personal.Prototypes takes.

    Features are listed in FEATURES order; one the entry lacks is None (read as nan).
    """
    rows = []
    for i, (name, e) in enumerate(load_calibrated(path).items(), 1):
        base = PROFILES.get(e["key"], PROFILES["auto"])
        rows.append({
            "index": i, "label": name, "key": e["key"], "kg": None, "reps": e["reps"],
            "reps_unsure": False, "rpe": None, "bouts": e["bouts"],
            "generic": f"{base['channel']}/{base['rest']}" if base["channel"] != "auto" else None,
            "trials": e["trials"], "features": [e["features"].get(k) for k in FEATURES],
            "shape": e.get("rep_shape"), "n_all": e["n_sensed"], "n_clean": e["n_clean"],
            "rep_s": e["rep_s"], "rom_m": e["rom_m"], "rotation_deg": e["rotation_deg"],
            "mean_velocity": e.get("mean_velocity"), "velocity_loss_pct": None,
            "calibrated": True})
    return rows


def _describe(e):
    direction = "up" if e["conc"] > 0 else "down"
    muscles = f"  [{', '.join(e['muscles'])}]" if e["muscles"] else ""
    return (f"{e['name']}: {e['channel']}, rest at {e['rest']}, lifts {direction}; "
            f"sensed {e['n_sensed']} for {e['reps']} reps, {e['rep_s']:.1f} s/rep, "
            f"{100 * e['rom_m']:.0f} cm{muscles}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.calibrate",
                                 description="Teach a custom exercise from one counted set.")
    ap.add_argument("--path", type=Path, default=DEFAULT_CAL_PATH, help="library file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="calibrate from a window of a stored session")
    add.add_argument("sid", help="session id, e.g. 2026-11-29")
    add.add_argument("start", type=float, help="window start, recording seconds")
    add.add_argument("end", type=float, help="window end, recording seconds")
    add.add_argument("name")
    add.add_argument("reps", type=int, help="true rep count (per side for one-sided lifts)")
    add.add_argument("--muscles", help="comma-separated")
    add.add_argument("--placement", choices=["wrist", "bar", "hand", "other"],
                     help="default: from the session")
    add.add_argument("--conc", choices=["up", "down"], help="direction of the lifting phase")
    sub.add_parser("list", help="show calibrated exercises")
    rem = sub.add_parser("remove", help="delete a calibrated exercise")
    rem.add_argument("name")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "add":
            from .pipeline import load_session       # lazy: pipeline pulls in the whole package
            _, meta, _, data = load_session(a.sid)
            placement = a.placement or (meta.get("sensor_info") or {}).get("placement") or "wrist"
            entry = calibrate_from_window(
                data, a.start, a.end, a.name, a.reps, a.muscles, placement, a.path,
                conc={"up": 1, "down": -1, None: None}[a.conc])
            print("saved", _describe(entry))
            if entry["count_err"]:
                print(f"note: the best signal is {entry['count_err']} off; a cleaner set would help")
        elif a.cmd == "list":
            entries = load_calibrated(a.path)
            for e in entries.values():
                print(_describe(e))
            if not entries:
                print("no calibrated exercises yet")
        elif not remove_calibrated(a.name, a.path):
            print(f"not found: {a.name}")
            return 1
        else:
            print(f"removed {a.name}")
    except (ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
