"""AirPods / headphone motion physics and Watch + AirPods multi-sensor fusion.

All zero-shot features are coordinate-frame-invariant (referenced to gravity and to
the lifter's own session upright gravity vector), so they work across AirPods Pro,
AirPods 3/4, AirPods Max, left/right earbud switching, and ear-canal tilt differences
starting on the very first workout with AirPods.
"""
from functools import lru_cache
import re

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, filtfilt, sosfiltfilt

from .core import vertical_acceleration

HEAD_FEATURES = [
    "head_tilt_deg",
    "head_tilt_range_deg",
    "head_rom_cm",
    "head_a_vert_rms",
    "head_gyro_rms",
    "head_wrist_rom_ratio",
    "head_wrist_corr",
    "head_pitch_wrist_corr",
]

HEAD_FP_CHANNELS = ("h_pose_x", "h_pose_y", "h_pose_z", "h_speed_up")
HEAD_FP_STEP = np.array([120, 120, 120, 30], float)

_UPRIGHT_CACHE = {}

_HEAD_PRIMARY_RE = re.compile(
    r"\b(pull[- ]?ups?|chin[- ]?ups?|dips?|push[- ]?ups?|calf|calves|hack squat)\b",
    re.IGNORECASE,
)
_FLOOR_CORE_RE = re.compile(
    r"\b(plank|crunch|sit[- ]?up|hollow|dead bug|ab wheel|leg raise)\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ filters
@lru_cache(maxsize=None)
def _butter(order, wn, btype):
    return butter(order, list(wn) if isinstance(wn, tuple) else wn, btype)


@lru_cache(maxsize=None)
def _sos(fs, lo, hi):
    band = (lo / (fs / 2), hi / (fs / 2)) if lo else hi / (fs / 2)
    return butter(2, band, "band" if lo else "low", output="sos")


def _bp(x, fs, lo=0.2, hi=3.0):
    if len(x) < 15:
        return x - np.mean(x, axis=0)
    b, a = _butter(2, (lo / (fs / 2), min(hi, 0.45 * fs) / (fs / 2)), "band")
    return filtfilt(b, a, x, axis=0)


def _lp(x, fs, fc=6.0):
    if len(x) < 15:
        return x
    b, a = _butter(4, min(fc, 0.45 * fs) / (fs / 2), "low")
    return filtfilt(b, a, x, axis=0)


def _position(a_up, fs):
    v = _bp(cumulative_trapezoid(_bp(a_up, fs), dx=1.0 / fs, initial=0), fs)
    return _bp(cumulative_trapezoid(v, dx=1.0 / fs, initial=0), fs)


def _unit_grav(grav):
    gn = np.linalg.norm(grav, axis=1, keepdims=True)
    return np.where(gn > 1e-6, grav / np.maximum(gn, 1e-6), np.array([0.0, 0.0, -1.0]))


def _resample_dict(sensor, t0, t1, fs, pad=0.0):
    t = sensor["t"]
    i0, i1 = np.searchsorted(t, t0 - pad, "left"), np.searchsorted(t, t1 + pad, "right")
    ts = t[i0:i1]
    if len(ts) < 2:
        return None
    a = max(t0 - pad, float(ts[0]))
    b = min(t1 + pad, float(ts[-1]))
    if b <= a + 2.0 / fs:
        return None
    tu = np.arange(a, b, 1.0 / fs)
    out = {"t": tu}
    for k, v in sensor.items():
        if k == "t" or v is None or isinstance(v, dict):
            continue
        arr = np.asarray(v)[i0:i1]
        if arr.ndim == 2:
            out[k] = np.column_stack([np.interp(tu, ts, arr[:, i]) for i in range(arr.shape[1])])
        else:
            out[k] = np.interp(tu, ts, arr.astype(float))
    return out


# ------------------------------------------------------------------ availability & posture
def has_head(data, t0=None, t1=None, min_coverage=0.80):
    """True when `data` carries an AirPods stream that validly covers [t0, t1]."""
    if not isinstance(data, dict):
        return False
    h = data.get("head")
    if not isinstance(h, dict) or "t" not in h or len(h["t"]) < 10:
        return False
    if t0 is None or t1 is None:
        return True
    ht = h["t"]
    if ht[0] > t0 + 1.0 or ht[-1] < t1 - 1.0:
        return False
    i0, i1 = np.searchsorted(ht, t0, "left"), np.searchsorted(ht, t1, "right")
    if i1 - i0 < 10:
        return False
    if h.get("valid") is not None:
        if float(np.mean(h["valid"][i0:i1])) < min_coverage:
            return False
    return True


def upright_reference(head_data):
    """Self-calibrating session upright gravity unit vector (ear-fit & model invariant).

    During a gym session the lifter spends the majority of time upright (rest, walking,
    standing sets). Taking the densest 50% cluster of low-motion gravity vectors recovers
    the lifter's upright head-frame gravity vector without assuming a fixed earbud angle.
    """
    key = (id(head_data), len(head_data["t"]), float(np.sum(head_data["grav"])))    # ids get reused
    if key in _UPRIGHT_CACHE:
        return _UPRIGHT_CACHE[key]
    g = _unit_grav(head_data["grav"])
    valid = head_data["valid"].astype(bool) if head_data.get("valid") is not None else np.ones(len(g), bool)
    acc_mag = np.linalg.norm(head_data["acc"], axis=1)
    quiet = valid & (acc_mag < 2.0)
    pool = g[quiet] if np.sum(quiet) >= 25 else g[valid] if np.any(valid) else g
    if not len(pool):
        ref = np.array([0.0, 0.0, -1.0])
    else:
        m0 = np.median(pool, axis=0)
        mn = float(np.linalg.norm(m0))
        m0 = m0 / mn if mn > 1e-6 else pool[0]
        dots = pool @ m0
        cut = float(np.percentile(dots, 50))
        tight = pool[dots >= cut]
        ref = tight.mean(axis=0) if len(tight) else m0
        rn = float(np.linalg.norm(ref))
        ref = ref / rn if rn > 1e-6 else np.array([0.0, 0.0, -1.0])
    _UPRIGHT_CACHE.clear()
    _UPRIGHT_CACHE[key] = ref
    return ref


def head_tilt_series(head_data, g_ref=None):
    """Instantaneous head tilt angle (degrees) relative to session upright gravity."""
    ref = upright_reference(head_data) if g_ref is None else g_ref
    g = _unit_grav(head_data["grav"])
    return np.degrees(np.arccos(np.clip(g @ ref, -1.0, 1.0)))


def is_head_primary_exercise(exercise_key, label=""):
    """True for exercises where hands are anchored and the head/body moves vertically."""
    if label and _HEAD_PRIMARY_RE.search(label):
        return True
    if exercise_key == "bodyweight" and not _FLOOR_CORE_RE.search(label or ""):
        return True
    return False


# ------------------------------------------------------------------ set features & priors
# Head tilt that means lying down, not looking down. First real recording (2026-12-31): bench
# 107-115 deg, every other lift <= 68 (curls and raises up to 55, looking at the hands).
LYING_DEG = 70.0
LYING_SURE_DEG = 95.0


def head_features(data, t0, t1, fs=25.0):
    """Compute head posture & head-wrist coupling features for [t0, t1], or None."""
    if not has_head(data, t0, t1) or t1 - t0 < 1.0:
        return None
    hd = _resample_dict(data["head"], t0, t1, fs, pad=0.0)
    wd = _resample_dict(data, t0, t1, fs, pad=0.0)
    if hd is None or wd is None:
        return None
    tu = hd["t"]
    # Align wrist onto head's exact uniform timestamps inside [t0, t1]
    wt = wd["t"]
    if len(tu) < 16 or len(wt) < 16:
        return None
    w_acc = np.column_stack([np.interp(tu, wt, wd["acc"][:, i]) for i in range(3)])
    w_grav = np.column_stack([np.interp(tu, wt, wd["grav"][:, i]) for i in range(3)])

    g_ref = upright_reference(data["head"])
    hg_hat = _unit_grav(hd["grav"])
    tilt = np.degrees(np.arccos(np.clip(hg_hat @ g_ref, -1.0, 1.0)))
    head_tilt_deg = float(np.median(tilt))
    head_tilt_range_deg = float(np.percentile(tilt, 95) - np.percentile(tilt, 5))

    a_head_up = vertical_acceleration(hd["acc"], hd["grav"])
    a_wrist_up = vertical_acceleration(w_acc, w_grav)
    h_pos = _position(a_head_up, fs)
    w_pos = _position(a_wrist_up, fs)
    head_rom_cm = float(100.0 * (np.percentile(h_pos, 95) - np.percentile(h_pos, 5)))
    wrist_rom_cm = float(100.0 * (np.percentile(w_pos, 95) - np.percentile(w_pos, 5)))

    head_a_vert_rms = float(np.sqrt(np.mean(a_head_up ** 2)))
    h_gyro = hd.get("gyro")
    head_gyro_rms = float(np.sqrt(np.mean(np.sum(h_gyro ** 2, axis=1)))) if h_gyro is not None else 0.0
    head_wrist_rom_ratio = float(head_rom_cm / max(wrist_rom_cm, 5.0))

    vh = _bp(cumulative_trapezoid(_bp(a_head_up, fs), dx=1.0 / fs, initial=0), fs)
    vw = _bp(cumulative_trapezoid(_bp(a_wrist_up, fs), dx=1.0 / fs, initial=0), fs)
    if np.std(vh) > 1e-4 and np.std(vw) > 1e-4:
        head_wrist_corr = float(np.corrcoef(vh, vw)[0, 1])
    else:
        head_wrist_corr = 0.0

    tilt_bp = _bp(tilt, fs)
    if np.std(tilt_bp) > 1e-3 and np.std(w_pos) > 1e-4:
        head_pitch_wrist_corr = float(np.corrcoef(tilt_bp, w_pos)[0, 1])
    else:
        head_pitch_wrist_corr = 0.0

    if head_tilt_deg >= LYING_DEG and head_tilt_range_deg < 30.0:
        posture = "lying"
    elif head_tilt_range_deg >= 20.0 and head_rom_cm >= 15.0:       # nodding alone is no hinge
        posture = "hinging"
    else:
        posture = "upright"

    hm = hg_hat.mean(0)
    return {
        "head_tilt_deg": head_tilt_deg,
        "head_tilt_range_deg": head_tilt_range_deg,
        "head_rom_cm": head_rom_cm,
        "head_a_vert_rms": head_a_vert_rms,
        "head_gyro_rms": head_gyro_rms,
        "head_wrist_rom_ratio": head_wrist_rom_ratio,
        "head_wrist_corr": head_wrist_corr,
        "head_pitch_wrist_corr": head_pitch_wrist_corr,
        "posture": posture,
        "h_gx": float(hm[0]),
        "h_gy": float(hm[1]),
        "h_gz": float(hm[2]),
    }


def _ramp(x, lo, hi, scale=0.30):
    """Smooth linear ramp: 0 at/below lo, scale at/above hi."""
    if x <= lo:
        return 0.0
    if x >= hi:
        return scale
    return scale * (x - lo) / (hi - lo)


def head_prior_penalty(hf, exercise_key, label=""):
    """Zero-shot biomechanics mismatch penalty (>= 0.0, capped at 0.45 in fingerprint units).

    Returns 0.0 when AirPods data is absent (`hf is None`) or physically consistent.
    """
    if hf is None:
        return 0.0
    tilt = float(hf.get("head_tilt_deg", 0.0))
    tilt_rng = float(hf.get("head_tilt_range_deg", 0.0))
    h_rom = float(hf.get("head_rom_cm", 0.0))
    ratio = float(hf.get("head_wrist_rom_ratio", 0.0))
    corr = float(hf.get("head_wrist_corr", 0.0))
    low_label = (label or "").lower()
    pen = 0.0

    if exercise_key == "bench":
        # Bench press: supine (head tilted ~75-95 deg) and stationary head.
        # Incline bench can sit around 45-60 deg, so only penalize clearly upright (< 40 deg).
        if "incline" in low_label:
            pen += _ramp(25.0 - tilt, 0.0, 20.0, 0.25)
        else:
            pen += _ramp(45.0 - tilt, 0.0, 25.0, 0.35)
        pen += _ramp(h_rom, 22.0, 42.0, 0.25)
    elif exercise_key in ("pulldown", "ohp", "curl", "pushdown", "lateral", "fly"):
        # Upright arm-dominant lifts: unless explicitly lying/incline (e.g. lying fly / incline curl).
        if "lying" not in low_label and "incline" not in low_label:
            pen += _ramp(tilt, LYING_DEG, LYING_SURE_DEG, 0.35)
        if h_rom > 15.0 and ratio > 0.50 and corr > 0.55:
            pen += _ramp(h_rom, 15.0, 32.0, 0.30)
    elif exercise_key in ("squat", "bss", "lunge"):
        # Whole-body vertical lower-body lifts: upright torso, head travels vertically with wrist.
        pen += _ramp(tilt, LYING_DEG, LYING_SURE_DEG, 0.35)
        if h_rom < 12.0:
            pen += _ramp(12.0 - h_rom, 0.0, 10.0, 0.30)
        if ratio < 0.25:
            pen += _ramp(0.25 - ratio, 0.0, 0.20, 0.20)
        if corr < 0.15:
            pen += _ramp(0.15 - corr, 0.0, 0.35, 0.15)
        if exercise_key in ("bss", "lunge") and tilt_rng > 35.0 and tilt > 30.0:
            # Strong deadlift-like hinge swing is unusual for upright split squats / lunges.
            pen += _ramp(tilt_rng, 35.0, 60.0, 0.15)
    elif exercise_key in ("deadlift", "rdl"):
        # Hinge + vertical rise: never flat lying, never completely motionless head.
        if tilt > 65.0 and tilt_rng < 15.0:
            pen += _ramp(tilt, 65.0, 85.0, 0.35)
        if h_rom < 10.0 and tilt_rng < 12.0:
            pen += _ramp(10.0 - h_rom, 0.0, 8.0, 0.30)
    elif exercise_key == "machine" and "lying" in low_label:
        # Still head only. No tilt rule: face down on the leg curl the head is held up
        # (25-37 deg on 2026-12-31), so expecting a flat head rejected the right exercise.
        pen += _ramp(h_rom, 22.0, 40.0, 0.25)
    elif is_head_primary_exercise(exercise_key, label):
        if h_rom < 12.0:
            pen += _ramp(12.0 - h_rom, 0.0, 10.0, 0.30)

    return float(min(pen, 0.45))


# ------------------------------------------------------------------ per-rep enrichment & edge rejection
def _rep_head_velocity(a_up, fs, conc=1):
    v = cumulative_trapezoid(a_up, dx=1.0 / fs, initial=0)
    v = v - np.linspace(0, v[-1], len(v))
    s = conc * v
    k = int(np.argmax(s))
    thr = 0.05 * max(float(s[k]), 1e-6)
    lo = k
    while lo > 0 and s[lo - 1] > thr:
        lo -= 1
    hi = k
    while hi < len(s) - 1 and s[hi + 1] > thr:
        hi += 1
    vc = np.abs(v[lo:hi + 1])
    return float(vc.mean()), float(np.trapezoid(vc, dx=1.0 / fs)), v


def annotate_reps_with_head(data, reps, fs=50.0, conc=1):
    """Attach per-rep AirPods metrics (`head_rom`, `head_mean_velocity`, `head_wrist_corr`,
    `head_tilt_deg`, `head_tilt_range_deg`) in-place when AirPods cover the set."""
    if not reps:
        return reps
    t0, t1 = reps[0]["t_start"], reps[-1]["t_end"]
    if not has_head(data, t0, t1):
        return reps
    hd = _resample_dict(data["head"], t0, t1, fs, pad=2.0)
    wd = _resample_dict(data, t0, t1, fs, pad=2.0)
    if hd is None or wd is None:
        return reps
    ht, wt = hd["t"], wd["t"]
    g_ref = upright_reference(data["head"])
    tilt = head_tilt_series(hd, g_ref)
    a_h = _lp(vertical_acceleration(hd["acc"], hd["grav"]), fs, 6.0)
    w_acc = np.column_stack([np.interp(ht, wt, wd["acc"][:, i]) for i in range(3)])
    w_grav = np.column_stack([np.interp(ht, wt, wd["grav"][:, i]) for i in range(3)])
    a_w = _lp(vertical_acceleration(w_acc, w_grav), fs, 6.0)

    for r in reps:
        i0, i1 = np.searchsorted(ht, r["t_start"]), np.searchsorted(ht, r["t_end"])
        if i1 - i0 < 6:
            continue
        hmv, hrom, vh = _rep_head_velocity(a_h[i0:i1 + 1], fs, conc=conc)
        _, _, vw = _rep_head_velocity(a_w[i0:i1 + 1], fs, conc=conc)
        corr = float(np.corrcoef(vh, vw)[0, 1]) if np.std(vh) > 1e-4 and np.std(vw) > 1e-4 else 0.0
        rtilt = tilt[i0:i1 + 1]
        r["head_rom"] = round(hrom, 3)
        r["head_mean_velocity"] = round(hmv, 3)
        r["head_wrist_corr"] = round(corr, 3)
        r["head_tilt_deg"] = round(float(np.median(rtilt)), 1)
        r["head_tilt_range_deg"] = round(float(np.ptp(rtilt)), 1)
    return reps


def head_edge_range(data, reps, exercise_key):
    """Edge cycles AirPods say were no reps (at most 1 per end). Evidence for vbt.head.trim,
    which has to earn its say: on 2026-12-31 it was right on 3 sets and wrong on 1.

    - Squat / BSS / Lunge: every real rep drops the head with the body; walk-out or re-rack
      moves the wrist without a matching head drop.
    - Bench Press: every real rep happens while lying flat on the bench; sitting down onto
      or sitting up from the bench shows upright head tilt or large pitch swing.
    Returns (first, end) only when an edge cycle is actually trimmed (leaving >= 3 reps), else None.
    """
    if len(reps) < 4 or exercise_key not in ("squat", "bss", "lunge", "bench"):
        return None
    if not has_head(data, reps[0]["t_start"], reps[-1]["t_end"]):
        return None
    if "head_rom" not in reps[0]:
        annotate_reps_with_head(data, reps)
    if not all("head_rom" in r for r in reps):
        return None

    first, end = 0, len(reps)
    if exercise_key in ("squat", "bss", "lunge"):
        med_hrom = float(np.median([r["head_rom"] for r in reps]))
        if med_hrom < 0.18:
            return None

        def odd(i):
            r = reps[i]
            return r["head_rom"] < 0.35 * med_hrom or (not r.get("ok", True) and r.get("head_wrist_corr", 1.0) < 0.20)
    else:
        med_tilt = float(np.median([r["head_tilt_deg"] for r in reps]))
        if med_tilt < 55.0:
            return None

        def odd(i):
            r = reps[i]
            return r["head_tilt_deg"] < 45.0 or r["head_tilt_range_deg"] > 25.0

    if odd(end - 1):
        end -= 1
    if end - first > 3 and odd(0):
        first = 1
    return (first, end) if (first > 0 or end < len(reps)) else None


def filter_deadlift_floor_contacts(data, contacts, t0, t1):
    """Drop a leading pre-pull bar roll-in / drop jolt when AirPods show no preceding lift."""
    if len(contacts) < 2 or not has_head(data, t0, t1):
        return list(contacts)
    c0 = contacts[0]
    win_a = max(t0 - 3.0, c0 - 5.0, float(data["head"]["t"][0]))
    if c0 - win_a < 0.8:
        return list(contacts)
    hf = head_features(data, win_a, c0, fs=25.0)
    if hf is not None and hf["head_rom_cm"] < 12.0 and hf["head_tilt_range_deg"] < 12.0:
        return list(contacts[1:])
    return list(contacts)


def is_walking_head(head_data, t0, t1, fs=25.0):
    """True when AirPods show steady low-amplitude walking head-bob (~1.4-2.6 Hz)."""
    if not isinstance(head_data, dict) or t1 - t0 < 2.5:
        return False
    hd = _resample_dict(head_data, t0, t1, fs, pad=2.0)
    if hd is None or len(hd["t"]) < int(2.5 * fs):
        return False
    a_up = vertical_acceleration(hd["acc"], hd["grav"])
    h_pos = _position(a_up, fs)
    m = (hd["t"] >= t0) & (hd["t"] <= t1)
    if int(np.sum(m)) < int(2.5 * fs):
        return False
    h_rom_cm = float(100.0 * (np.percentile(h_pos[m], 95) - np.percentile(h_pos[m], 5)))
    if h_rom_cm >= 10.0:
        return False
    x = _bp(a_up, fs, 0.8, 3.5)[m]
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom < 1e-6:
        return False
    ac = np.correlate(x, x, "full")[len(x) - 1:] / denom
    lo = max(1, int(fs / 2.6))
    hi = min(len(ac) - 1, int(fs / 1.4))
    if hi <= lo:
        return False
    return float(np.max(ac[lo:hi + 1])) >= 0.45


# ------------------------------------------------------------------ fingerprint channels
def head_channels(head_data, tu, fs=25.0):
    """Resample AirPods stream onto uniform wrist clock `tu` -> N x 4 fingerprint channels."""
    ht = head_data["t"]
    grav = np.column_stack([np.interp(tu, ht, head_data["grav"][:, i]) for i in range(3)])
    acc = np.column_stack([np.interp(tu, ht, head_data["acc"][:, i]) for i in range(3)])
    pose = _unit_grav(grav)
    up = vertical_acceleration(acc, grav)
    up_bp = sosfiltfilt(_sos(fs, 0.15, 3.0), up, axis=0)
    speed = sosfiltfilt(_sos(fs, 0.15, 3.0), cumulative_trapezoid(up_bp, dx=1.0 / fs, initial=0), axis=0)
    pose_lp = sosfiltfilt(_sos(fs, 0, 3.0), pose, axis=0)
    return np.column_stack([pose_lp, speed / 0.5])
