"""How close to failure was a set, and did the form hold?

Both answers come from the per-rep kinematics that `vbt.workout.analyze_set` already
produces (`RepMetrics` dicts, also the "reps" of a report):

* `compute_failure_score`: velocity loss, concentric slow-down and range-of-motion loss
  (plus heart rate when recorded) combined into one 0-100 score, with estimated reps in
  reserve (RIR) and RPE;
* `analyze_form`: rep-to-rep consistency and a list of individual "slips";
* `compute_hr_zones` / `set_hr_stats`: heart-rate summaries for a workout or one set.

The reference values are starting points in the range reported for velocity-based training,
NOT fitted to this user's checked workouts. Compare `estimated_rpe` with the logged RPE
before relying on it. Velocity only shows fatigue when reps are lifted with intent: a set
that is deliberately slowed down looks more tired than it is.

Missing evidence is never invented: a component that can't be computed is None and its
weight goes to the others; with no evidence at all the score itself is None.
"""
from datetime import datetime

import numpy as np

# Velocity loss (%) within a set at which it is typically at failure, per exercise key.
FAILURE_VL_REF = {
    "squat": 42.0, "deadlift": 40.0, "bench": 55.0, "ohp": 52.0, "rdl": 44.0,
    "hipthrust": 45.0, "bss": 45.0, "lunge": 45.0, "pulldown": 48.0, "row": 48.0,
    "pushdown": 50.0, "curl": 50.0, "lateral": 50.0, "extension": 50.0, "fly": 50.0,
    "default": 48.0,
}

UNILATERAL = ("bss", "lunge")       # one set = one bout per leg; fatigue is per leg
WEIGHTS = {"vl": 0.65, "grind": 0.25, "rom": 0.10}
HR_WEIGHT = 0.10                    # heart rate lags and also reflects conditioning: a hint only
FULL_ROM = 0.65                     # a rep travelling >= 65% of the median counts as a full rep
MAX_ROM = 1.8                       # more than this is an unrack or walk-out, not a rep
GRIND_FREE, GRIND_REF = 1.1, 1.9    # concentric time / best: no fatigue ... failure
ROM_FREE, ROM_REF = 5.0, 30.0       # ROM drop (%): noise ... failure
HR_REF = 50.0                       # rise during a set (bpm) that scores 100

# score -> reps in reserve (piecewise linear)
_RIR_SCORE = (0.0, 25.0, 50.0, 70.0, 85.0, 100.0)
_RIR_VALUE = (6.0, 4.5, 3.0, 1.5, 0.5, 0.0)
_ZONES = ((20, "warmup"), (40, "speed"), (65, "hypertrophy"), (85, "near_failure"))
_ZONE_TEXT = {
    "warmup": "very easy, warm-up territory",
    "speed": "fast and fresh, far from failure",
    "hypertrophy": "solid working effort with reps left",
    "near_failure": "close to failure",
    "true_failure": "at or right next to failure",
}


def _num(rep, key):
    """rep[key] as a finite float, else nan."""
    try:
        v = float(rep.get(key))
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _col(reps, key):
    return np.array([_num(r, key) for r in reps], float)


def _round(x, n=1):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _clip100(x):
    return float(np.clip(x, 0.0, 100.0))


def _usable(reps, min_rom=FULL_ROM):
    """Reps that carry fatigue information, in order.

    `ok` is False for a rep under half the set's median velocity, which is exactly what a
    true grinder looks like. Such reps are kept when they come at the end of the set (last
    three, never the first) and travel a full range. Earlier flagged cycles are setup.
    """
    reps = [r for r in (reps or []) if r]
    if not reps:
        return []
    rom, mv = _col(reps, "rom"), _col(reps, "mean_velocity")
    valid = np.isfinite(rom) & np.isfinite(mv) & (rom > 0) & (mv > 0)
    if not valid.any():
        return []
    ok = np.array([bool(r.get("ok", True)) for r in reps])
    ref = float(np.median(rom[valid & ok] if (valid & ok).any() else rom[valid]))
    tail = max(1, len(reps) - 3)
    return [r for i, r in enumerate(reps)
            if valid[i] and min_rom * ref <= rom[i] <= MAX_ROM * ref and (ok[i] or i >= tail)]


def _units(reps, exercise_key):
    """The set as independent bouts: [set], or one list per leg for unilateral lifts."""
    reps = [r for r in (reps or []) if r]
    if exercise_key in UNILATERAL and len(reps) >= 6 and np.isfinite(_col(reps, "t_turn")).all():
        from .workout import split_bouts
        return split_bouts(reps, 2)
    return [reps]


def _components(reps, vl_ref, fallback_vl):
    """Fatigue components of one bout; None where the evidence is missing."""
    use = _usable(reps)
    n = len(use)
    vl = ratio = drop = None
    if n >= 3:
        mv = _col(use, "mean_velocity")
        vl = float(100 * (mv.max() - mv[-2:].mean()) / mv.max())
        con = _col(use, "concentric_s")
        if np.isfinite(con).all() and con.min() > 0:
            ratio = float(con[-2:].mean() / con.min())
    if n >= 4:
        rom = _col(use, "rom")
        base = float(np.median(rom[:min(3, n // 2)]))
        drop = float(100 * (base - rom[-2:].mean()) / base)
    measured = vl is not None
    if vl is None and fallback_vl is not None and np.isfinite(fallback_vl):
        vl = float(fallback_vl)
    return {
        "n_reps": len(reps), "n_used": n, "vl_pct": vl, "vl_measured": measured,
        "grinders": sum(not r.get("ok", True) for r in use),
        "vl_score": None if vl is None else _clip100(100 * vl / vl_ref),
        "grind_ratio": ratio,
        "grind_score": None if ratio is None
        else _clip100(100 * (ratio - GRIND_FREE) / (GRIND_REF - GRIND_FREE)),
        "rom_drop_pct": drop,
        "rom_fatigue_score": None if drop is None
        else _clip100(100 * (drop - ROM_FREE) / (ROM_REF - ROM_FREE)),
    }


def _hr_score(hr_stats):
    """0-100 from the heart-rate rise during the set, or None."""
    if not hr_stats:
        return None
    delta = _num(hr_stats, "delta_bpm")
    if not np.isfinite(delta):
        delta = _num(hr_stats, "peak_bpm") - _num(hr_stats, "start_bpm")
    return _clip100(100 * delta / HR_REF) if np.isfinite(delta) else None


def _composite(c, hr):
    """(weighted score or None, weights used). Heart rate alone never makes a score."""
    parts = {"vl": c["vl_score"], "grind": c["grind_score"], "rom": c["rom_fatigue_score"]}
    w = {k: WEIGHTS[k] for k, v in parts.items() if v is not None}
    if not w:
        return None, {}
    share = (1 - HR_WEIGHT) if hr is not None else 1.0
    total = sum(w.values())
    w = {k: share * v / total for k, v in w.items()}
    if hr is not None:
        w["hr"] = HR_WEIGHT
        parts["hr"] = hr
    return float(sum(w[k] * parts[k] for k in w)), {k: round(v, 3) for k, v in w.items()}


def _confidence(c):
    if not c["vl_measured"] or c["n_used"] < 3:
        return "low"
    share = c["n_used"] / max(c["n_reps"], 1)
    if c["n_used"] >= 5 and share >= 0.8 and not c["grinders"]:
        return "high"
    # a slow last cycle may be a grinder or the re-rack, so it caps confidence at medium
    return "medium" if share >= 0.5 else "low"


def _explain(score, zone, rir, c, hr_stats, hr, confidence, per_leg):
    bits = []
    if c["vl_pct"] is not None:
        bits.append(f"rep speed fell {c['vl_pct']:.0f}% from the fastest rep to the last two")
    if c["grind_ratio"] is not None and c["grind_ratio"] > GRIND_FREE:
        bits.append(f"the last lifts took {c['grind_ratio']:.1f}x as long as the quickest one")
    if c["rom_drop_pct"] is not None and c["rom_drop_pct"] > ROM_FREE:
        bits.append(f"range of motion shrank {c['rom_drop_pct']:.0f}%")
    if hr is not None:
        delta = _num(hr_stats, "delta_bpm")
        if np.isfinite(delta):
            bits.append(f"heart rate changed by {delta:+.0f} bpm")
    text = f"Failure score {score}/100: {_ZONE_TEXT[zone]}, about {rir:g} reps in reserve"
    text += f" ({'; '.join(bits)})." if bits else "."
    if per_leg:
        text += " Scored on the more tired side."
    if confidence == "low":
        text += " Low confidence: too few clean reps to be sure."
    elif c["grinders"]:
        text += " It includes a very slow final rep, which could also be the re-rack."
    return text


def compute_failure_score(reps, exercise_key="default", velocity_loss_pct=None, hr_stats=None):
    """Estimate how close a set came to muscular failure.

    reps: rep dicts (`RepMetrics` / report "reps").
    exercise_key: PROFILES key; unknown keys use the default reference.
    velocity_loss_pct: used only when fewer than 3 usable reps are given. The value from
        `analyze_set` leaves out flagged reps and so misses true grinders.
    hr_stats: optional dict from `set_hr_stats`.

    Returns score (int 0-100), estimated_rir (0-6), estimated_rpe (5-10), zone,
    effective_reps, confidence, vl_pct, components and explanation. Without usable
    evidence, score / RIR / RPE / zone are None, effective_reps is 0 and confidence "low".
    """
    vl_ref = FAILURE_VL_REF.get(exercise_key, FAILURE_VL_REF["default"])
    units = _units(reps, exercise_key)
    single = len(units) == 1
    fallback = _num({"v": velocity_loss_pct}, "v") if single else None
    hr = _hr_score(hr_stats)
    scored = []
    for u in units:
        c = _components(u, vl_ref, fallback)
        s, w = _composite(c, hr)
        scored.append((-1.0 if s is None else s, s, w, c))
    _, raw, weights, c = max(scored, key=lambda x: x[0])
    components = {
        "vl_pct": _round(c["vl_pct"]), "vl_ref_pct": vl_ref, "vl_score": _round(c["vl_score"]),
        "grind_ratio": _round(c["grind_ratio"], 2), "grind_score": _round(c["grind_score"]),
        "rom_drop_pct": _round(c["rom_drop_pct"]),
        "rom_fatigue_score": _round(c["rom_fatigue_score"]),
        "hr_score": _round(hr), "weights": weights,
        "n_reps": c["n_reps"], "n_used": c["n_used"],
    }
    if raw is None:
        return {"score": None, "estimated_rir": None, "estimated_rpe": None, "zone": None,
                "effective_reps": 0, "confidence": "low", "vl_pct": None,
                "components": components,
                "explanation": "Not enough clean reps to estimate how close this set was to failure."}
    score = int(round(_clip100(raw)))
    rir = round(float(np.interp(score, _RIR_SCORE, _RIR_VALUE)), 1)
    rpe = round(float(np.clip(10.0 - rir, 5.0, 10.0)), 1)
    zone = next((name for limit, name in _ZONES if score < limit), "true_failure")
    # "effective" reps: roughly the last five before failure
    effective = int(np.clip(round(5.0 - rir), 0, max(c["n_reps"], 0)))
    confidence = _confidence(c)
    return {"score": score, "estimated_rir": rir, "estimated_rpe": rpe, "zone": zone,
            "effective_reps": effective, "confidence": confidence, "vl_pct": _round(c["vl_pct"]),
            "components": components,
            "explanation": _explain(score, zone, rir, c, hr_stats, hr, confidence, not single)}


# ------------------------------------------------------------------ form
_SEVERITY_COST = {"minor": 2.0, "moderate": 5.0, "severe": 9.0}


def _severity(x, moderate, severe):
    return "severe" if x >= severe else "moderate" if x >= moderate else "minor"


def _cv(x):
    x = x[np.isfinite(x)]
    return float(x.std() / x.mean()) if len(x) >= 2 and x.mean() > 0 else None


def _baseline(x):
    """Median of the first three finite values: how the set looked while fresh."""
    x = x[np.isfinite(x)]
    return float(np.median(x[:3])) if len(x) else np.nan


def analyze_form(reps):
    """Rep-to-rep consistency of a set, and the individual reps where form slipped.

    Every rep is compared with the set's own first three reps, so this measures change
    within the set, not whether the technique is good in absolute terms.

    Returns form_score (0-100, None with fewer than 3 usable reps), rom_cv, rom_drift_pct
    (negative = getting shorter), tempo_cv, rot_drift_deg and slips:
    [{rep, type, severity: minor|moderate|severe, detail}].
    """
    use = _usable(reps, min_rom=0.5)
    if len(use) < 3:
        return {"form_score": None, "rom_cv": None, "rom_drift_pct": None, "tempo_cv": None,
                "rot_drift_deg": None, "slips": []}
    rom, con = _col(use, "rom"), _col(use, "concentric_s")
    ecc, rot, dur = _col(use, "eccentric_s"), _col(use, "rotation_deg"), _col(use, "rep_s")
    rom0, con0, ecc0, rot0 = (_baseline(x) for x in (rom, con, ecc, rot))
    slips = []

    def slip(i, kind, severity, detail):
        slips.append({"rep": int(use[i].get("n") or i + 1), "type": kind,
                      "severity": severity, "detail": detail})

    for i in range(len(use)):
        short = 100 * (1 - rom[i] / rom0)
        if short >= 15:
            slip(i, "rom_shortening", _severity(short, 22, 32),
                 f"range of motion {short:.0f}% shorter than the first reps")
        if con0 > 0 and con[i] / con0 >= 1.5:
            slip(i, "sticking_point_grind", _severity(con[i] / con0, 1.9, 2.5),
                 f"lifting phase {con[i]:.1f} s vs {con0:.1f} s at the start")
        # comparisons with nan are False, so sources without these channels add no slips
        off = abs(rot[i] - rot0)
        limit = max(12.0, 0.35 * rot0) if np.isfinite(rot0) else np.nan
        if off > limit:
            slip(i, "rotation_instability", _severity(off / limit, 1.5, 2.2),
                 f"wrist rotation {rot[i]:.0f} deg vs {rot0:.0f} deg at the start")
        if ecc0 >= 0.6 and ecc[i] < 0.6 * ecc0:
            slip(i, "rushed_eccentric", _severity(1 - ecc[i] / ecc0, 0.55, 0.7),
                 f"lowering phase {ecc[i]:.1f} s vs {ecc0:.1f} s at the start")

    rom_cv, tempo_cv = _cv(rom), _cv(dur)
    drift = float(100 * (rom[-2:].mean() - rom0) / rom0)
    r = rot[np.isfinite(rot)]
    rot_drift = float(r[-2:].mean() - rot0) if len(r) >= 3 else None
    score = 100.0
    score -= min(30.0, 150 * max(0.0, (rom_cv or 0.0) - 0.05))
    score -= min(20.0, 80 * max(0.0, (tempo_cv or 0.0) - 0.10))
    score -= min(20.0, max(0.0, -drift - 5.0))
    score -= min(40.0, sum(_SEVERITY_COST[s["severity"]] for s in slips))
    return {"form_score": int(round(_clip100(score))), "rom_cv": _round(rom_cv, 3),
            "rom_drift_pct": _round(drift), "tempo_cv": _round(tempo_cv, 3),
            "rot_drift_deg": _round(rot_drift), "slips": slips}


# ------------------------------------------------------------------ heart rate
_T_KEYS = ("seconds_elapsed", "t", "seconds", "time_s", "time", "timestamp")
_BPM_KEYS = ("bpm", "hr", "heart_rate", "heartrate", "heartRate", "value")
MAX_HOLD_S = 30.0      # a sample stands for at most this long; longer gaps are unrecorded time


def _seconds(v):
    """A time value as seconds: numbers (epoch ns/us/ms are scaled), datetimes, ISO text."""
    if hasattr(v, "timestamp"):
        return float(v.timestamp())
    try:
        x = float(v)
    except (TypeError, ValueError):
        try:
            return datetime.fromisoformat(str(v).strip()).timestamp()
        except ValueError:
            return np.nan
    for limit, scale in ((1e17, 1e9), (1e14, 1e6), (1e11, 1e3)):
        if abs(x) > limit:
            return x / scale
    return x


def _hr_arrays(src):
    """(t seconds or None, bpm) from a DataFrame, dict of columns, dict rows, pairs or bpm list."""
    if src is None:
        return None, np.array([])
    if hasattr(src, "columns"):
        src = {c: src[c].tolist() for c in src.columns}
    if isinstance(src, dict):
        tk = next((k for k in _T_KEYS if k in src), None)
        bk = next((k for k in _BPM_KEYS if k in src), None)
        if bk is None:
            return None, np.array([])
        times, bpm = (list(src[tk]) if tk else None), list(src[bk])
    else:
        rows = list(src)
        if not rows:
            return None, np.array([])
        if isinstance(rows[0], dict):
            keys = set().union(*rows)
            tk = next((k for k in _T_KEYS if k in keys), None)
            bk = next((k for k in _BPM_KEYS if k in keys), None)
            if bk is None:
                return None, np.array([])
            times = [r.get(tk) for r in rows] if tk else None
            bpm = [r.get(bk) for r in rows]
        elif np.ndim(rows[0]) == 1:
            times, bpm = [r[0] for r in rows], [r[1] for r in rows]
        else:
            times, bpm = None, rows
    b = np.array([_num({"v": x}, "v") for x in bpm], float)
    return (None if times is None else np.array([_seconds(x) for x in times], float)), b


def compute_hr_zones(hr_df_or_rows, max_hr=190):
    """Average / max / min heart rate and seconds per zone.

    Zones by share of max_hr: z1 < 60%, z2 60-70%, z3 70-80%, z4 80-90%, z5 >= 90% (z1
    includes everything lower, so the zones add up to the recorded time). A sample holds
    until the next one, at most 30 s. Samples without times count as 1 s each.
    """
    t, b = _hr_arrays(hr_df_or_rows)
    good = np.isfinite(b) & (b > 0)
    if t is not None:
        good &= np.isfinite(t)
    b = b[good]
    zones = {f"z{i}": 0.0 for i in range(1, 6)}
    if not len(b):
        return {"avg_bpm": None, "max_bpm": None, "min_bpm": None, "n_samples": 0,
                "zone_seconds": zones}
    hold = np.ones(len(b))
    if t is not None:
        t = t[good]
        o = np.argsort(t, kind="stable")
        t, b = t[o], b[o]
        if len(t) > 1:
            dt = np.diff(t)
            hold = np.minimum(np.r_[dt, np.median(dt)], MAX_HOLD_S)
    z = np.digitize(b / float(max_hr), [0.6, 0.7, 0.8, 0.9])
    for i in range(5):
        zones[f"z{i + 1}"] = round(float(hold[z == i].sum()), 1)
    avg = float(np.average(b, weights=hold)) if hold.sum() > 0 else float(b.mean())
    return {"avg_bpm": round(avg, 1), "max_bpm": round(float(b.max()), 1),
            "min_bpm": round(float(b.min()), 1), "n_samples": int(len(b)), "zone_seconds": zones}


def set_hr_stats(hr_t, hr_bpm, t0, t1):
    """Heart rate around one set (times on the recording clock), or None without samples.

    Start is the median from 15 s before to 3 s into the set. Heart rate lags effort, so
    the peak is looked for until 15 s after the set ends.
    """
    if hr_t is None or hr_bpm is None or t0 is None or t1 is None:
        return None
    t, b = np.asarray(hr_t, float), np.asarray(hr_bpm, float)
    if t.shape != b.shape or not t.size:
        return None
    good = np.isfinite(t) & np.isfinite(b) & (b > 0)
    t, b = t[good], b[good]
    during = b[(t >= t0) & (t <= t1)]
    reach = b[(t >= t0) & (t <= t1 + 15.0)]
    if not len(reach):
        return None
    before = b[(t >= t0 - 15.0) & (t <= t0 + 3.0)]
    start = float(np.median(before)) if len(before) else float(reach[0])
    peak = float(reach.max())
    avg = float(during.mean()) if len(during) else float(reach.mean())
    return {"start_bpm": round(start, 1), "peak_bpm": round(peak, 1), "avg_bpm": round(avg, 1),
            "delta_bpm": round(peak - start, 1)}
