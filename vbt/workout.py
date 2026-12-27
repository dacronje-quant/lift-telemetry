"""Per-set rep segmentation, velocity and motion-signature features for a
whole-workout recording once set windows and exercises are known.

Exercise profiles encode two facts the generic pipeline can't guess:

* which signal counts reps best. Vertical wrist position works for bar
  lifts, but for elbow-hinge lifts (curl, pushdown) the forearm *rotation*
  (gravity seen on the watch X axis) is far cleaner;
* where the rest point of a rep is (top or bottom) and which way the
  concentric goes. Pulldown and pushdown are concentric *downwards*.
"""
import json
from pathlib import Path
import re
from functools import lru_cache
from dataclasses import dataclass, asdict
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import median_filter, uniform_filter1d

from .core import vertical_acceleration

G = 9.80665
GHOST_MIN_PERIOD_S = 3.0   # ghosts only appear when the real reps are this far apart
GHOST_ROM = 0.06    # a cycle travelling < 6% of the set's typical rep is a filter ghost (0 = off)
GHOST_BOTTOM_LIFTS = ("deadlift",)   # rest-at-bottom lifts that also get ghost rejection

# channel: rep-counting signal: "pos" vertical position, "gx"/"gy"/"gz" gravity on a
#          watch axis (forearm rotation), "auto" = pick the most regular one
# rest:    "top" / "bottom" = where the rep starts and ends (ZUPT boundary)
# conc:    +1 concentric moves the wrist up, -1 down
# bouts:   independent groups of reps in one set (split squat: left + right leg)
# mvt:     minimum velocity threshold for e1RM (m/s); None = no 1RM model
# upright: count on the height the right way up (see counting_signal); only where that is measured better
# visible: False when the watch wrist barely moves (machines, bodyweight on the
#          hands); the aligner may skip such sets cheaply
PROFILES = {
    "bench":    dict(channel="pos", rest="top", conc=+1, bouts=1, mvt=0.17, upright=True),
    "deadlift": dict(channel="pos", rest="bottom", conc=+1, bouts=1, mvt=0.15, floor=True),
    "rdl":      dict(channel="pos", rest="top", conc=+1, bouts=1, mvt=None),
    "squat":    dict(channel="pos", rest="top", conc=+1, bouts=1, mvt=0.30),
    "ohp":      dict(channel="pos", rest="bottom", conc=+1, bouts=1, mvt=0.19),
    "bss":      dict(channel="pos", rest="top", conc=+1, bouts=2, mvt=None),
    "lunge":    dict(channel="pos", rest="top", conc=+1, bouts=2, mvt=None),
    "hipthrust": dict(channel="pos", rest="bottom", conc=+1, bouts=1, mvt=None),
    "pulldown": dict(channel="pos", rest="top", conc=-1, bouts=1, mvt=None),
    "row":      dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None),
    "pushdown": dict(channel="gx", rest="top", conc=-1, bouts=1, mvt=None),
    "curl":     dict(channel="gx", rest="bottom", conc=+1, bouts=1, mvt=None),
    "lateral":  dict(channel="pos", rest="bottom", conc=+1, bouts=1, mvt=None),
    "extension": dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None),
    "fly":      dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None),
    "machine":  dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None, visible=False),
    "bodyweight": dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None, visible=False),
    "auto":     dict(channel="auto", rest="bottom", conc=+1, bouts=1, mvt=None),
}

# first match wins, so specific phrases go before generic ones
_KEYWORDS = [("kickback", "extension"), ("row", "row"), ("shoulder press", "ohp"),
             ("romanian", "rdl"), ("rdl", "rdl"), ("stiff leg", "rdl"),
             ("split squat", "bss"), ("lunge", "lunge"), ("step up", "lunge"),
             ("leg press", "machine"), ("leg extension", "machine"), ("leg curl", "machine"),
             ("calf", "machine"), ("hip abduction", "machine"), ("hip adduction", "machine"),
             ("pull up", "bodyweight"), ("pull-up", "bodyweight"), ("chin up", "bodyweight"),
             ("chin-up", "bodyweight"), ("dip", "bodyweight"), ("push up", "bodyweight"),
             ("push-up", "bodyweight"), ("plank", "bodyweight"), ("crunch", "bodyweight"),
             ("hip thrust", "hipthrust"), ("glute bridge", "hipthrust"),
             ("deadlift", "deadlift"), ("bench", "bench"), ("chest press", "bench"),
             ("squat", "squat"), ("overhead press", "ohp"), ("shoulder press", "ohp"),
             ("military press", "ohp"), ("pulldown", "pulldown"), ("pull down", "pulldown"),
             ("pushdown", "pushdown"), ("push down", "pushdown"), ("row", "row"),
             ("curl", "curl"), ("lateral raise", "lateral"), ("front raise", "lateral"),
             ("raise", "lateral"), ("skull", "extension"), ("triceps extension", "extension"),
             ("overhead extension", "extension"), ("fly", "fly"), ("flye", "fly")]


_EQUIPMENT = {"barbell", "dumbbell", "dumbbells", "db", "bb", "cable", "machine", "smith", "ez", "bar",
              "kettlebell", "kb", "band", "the", "with", "on", "and", "a"}


def exercise_words(name):
    """The words that identify a movement, ignoring equipment and plurals:
    'Rope Cable Triceps Pushdown' and 'Triceps Rope Pushdown' -> {'rope', 'tricep', 'pushdown'}."""
    words = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).split()
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                     for w in words if w not in _EQUIPMENT)


ALIASES = Path(__file__).resolve().parents[1] / "data/aliases.json"
_alias_cache = {}


def _aliases():
    """{lower-case name: canonical name} from data/aliases.json (user-confirmed groups)."""
    try:
        mtime = ALIASES.stat().st_mtime
    except OSError:
        return {}
    if _alias_cache.get("mtime") != mtime:
        groups = json.loads(ALIASES.read_text()).get("same", [])
        _alias_cache.update(mtime=mtime, map={n.strip().lower(): g[0] for g in groups for n in g})
    return _alias_cache["map"]


def canonical_name(name):
    """The confirmed canonical name for an exercise name (itself when not listed)."""
    return _aliases().get((name or "").strip().lower(), name)


def same_exercise(a, b):
    """Same exercise under another app's or day's name: confirmed aliases
    (data/aliases.json) first, then a strict word rule: 'Bench Press (Barbell)' =
    'Bench Press', but 'Hammer Curl' != 'Curl' (different movements)."""
    if not a or not b:
        return False
    if canonical_name(a).strip().lower() == canonical_name(b).strip().lower():
        return True
    wa, wb = exercise_words(a), exercise_words(b)
    return bool(wa) and wa == wb


def exercise_key(name):
    """Map a logged exercise name (any app) to a PROFILES key ("auto" if unknown).

    Whole-word matching: "Dumbbell Row (knee on bench)" is a row, not a bench press,
    and "narrow grip" contains no row.
    """
    low = " " + re.sub(r"[^a-z0-9-]+", " ", (name or "").lower()) + " "
    for kw, key in _KEYWORDS:
        if f" {kw} " in low or f" {kw}s " in low or f" {kw}es " in low:
            return key
    return "auto"


def split_bouts(reps, n_bouts):
    """Split a rep list at gaps > 2x the median turnaround spacing (unilateral work)."""
    if n_bouts < 2 or len(reps) < 3:
        return [list(reps)]
    tt = np.array([r["t_turn"] for r in reps])
    gaps = np.diff(tt)
    cut = np.flatnonzero(gaps > 2.0 * np.median(gaps))
    edges = [0, *(cut + 1), len(reps)]
    return [list(reps[edges[j]:edges[j + 1]]) for j in range(len(edges) - 1)]


def count_verdict(reps, logged, n_bouts=1, floor_reps=None):
    """Compare a logged rep count with what the watch saw.

    Each unit (the set, or each bout of a unilateral set) has an ambiguity
    interval [clean cycles, all cycles]: flagged edge cycles (unrack, setup
    pull, re-rack) may or may not be reps. Returns (verdict, delta, bouts, bouts_clean)
    with verdict in match / ambiguous / watch fewer / watch more.
    """
    units = split_bouts(reps, n_bouts)
    bouts = [len(u) for u in units]
    clean = [sum(r["ok"] for r in u) for u in units]
    if floor_reps is not None and floor_reps >= 2 and n_bouts == 1:
        # floor lifts: the floor contacts are the count (see floor_contacts). When they
        # disagree with the log, the range spanned by contacts and cycles decides, so the
        # label never contradicts the count shown and is never stricter than cycles alone.
        lo, hi = min(clean[0], floor_reps), max(bouts[0], floor_reps)
        if floor_reps == logged:
            return "match", 0, [floor_reps], clean
        if lo <= logged <= hi:
            return "ambiguous", 0, [floor_reps], clean
        return ("watch fewer", logged - hi, [floor_reps], clean) if logged > hi \
            else ("watch more", lo - logged, [floor_reps], clean)
    verdicts = []
    for lo_n, hi_n in zip(clean, bouts):
        if hi_n == logged:
            verdicts.append(("match", 0))
        elif lo_n <= logged <= hi_n:
            verdicts.append(("ambiguous", 0))
        elif logged > hi_n:
            verdicts.append(("watch fewer", logged - hi_n))
        else:
            verdicts.append(("watch more", lo_n - logged))
    rank = {"match": 0, "ambiguous": 1, "watch fewer": 2, "watch more": 2}
    v, delta = max(verdicts, key=lambda x: (rank[x[0]], x[1]))
    return v, delta, bouts, clean


@lru_cache(maxsize=None)
def _butter(order, wn, btype):
    """Filter design is pure and ~0.4 ms per call; the aligner asks ~60k times per
    session for the same few designs (2026-11-22 profile: 22 of 82 s). Cache it."""
    return butter(order, list(wn) if isinstance(wn, tuple) else wn, btype)


def _bp(x, fs, lo=0.2, hi=3.0):
    b, a = _butter(2, (lo / (fs / 2), hi / (fs / 2)), "band")
    return filtfilt(b, a, x, axis=0)


def _lp(x, fs, fc=6.0):
    b, a = _butter(4, fc / (fs / 2), "low")
    return filtfilt(b, a, x, axis=0)


def resample(data, t0, t1, fs=100.0, pad=4.0):
    """Cut [t0-pad, t1+pad] and resample every channel present onto a uniform grid."""
    t = data["t"]
    # t is sorted (recording clock), so a slice equals the boolean mask and costs O(log n)
    # instead of a full pass and copy per call (detect_sets calls this ~30k times a session)
    i0, i1 = np.searchsorted(t, t0 - pad, "left"), np.searchsorted(t, t1 + pad, "right")
    ts = t[i0:i1]
    tu = np.arange(ts[0], ts[-1], 1.0 / fs)
    out = {"t": tu}
    for k, v in data.items():
        if k == "t" or v is None:
            continue
        v = np.asarray(v)[i0:i1]
        out[k] = np.column_stack([np.interp(tu, ts, v[:, i]) for i in range(v.shape[1])]) \
            if v.ndim == 2 else np.interp(tu, ts, v)
    return out


def position(a_up, fs):
    """Band-passed double integral of vertical accel: drift-free relative height (m)."""
    v = _bp(cumulative_trapezoid(_bp(a_up, fs), dx=1 / fs, initial=0), fs)
    return _bp(cumulative_trapezoid(v, dx=1 / fs, initial=0), fs)


def counting_signal(a_up, fs):
    """Wrist height, upside down: what the peak-based counting and set finding run on.

    Those rules (rest points, ghost cycles, edge reps, the aligner's weights) were tuned on
    five workouts while up and down were swapped (see vbt.core.vertical_acceleration). Turning
    this signal the right way up as well was measured on 2026-12-27: public RecoFit exact
    28.9 -> 41.2% and bench 33 -> 48%, but squat 68 -> 11% and sensor-only readiness 27.3 ->
    19.2%. So counting keeps the signal it was tuned on; only speeds use the true direction.
    """
    return -position(a_up, fs)


def drift_free_velocity(a_up, fs):
    """Vertical velocity (m/s, up +) through a whole set, from upward acceleration.

    Plain integration drifts. Within a set the hand is still or moves up as much as down, so the
    running median of the integral over ~6 s IS the drift; it is smoothed and taken out. Unlike a
    0.2 Hz high-pass this leaves slow reps and pauses alone: a paused 110 kg squat shows as clean
    down / up / still, where the band-passed height invents 0.15 m/s "reps" in the pause.
    """
    v = cumulative_trapezoid(_lp(a_up, fs, 6.0), dx=1 / fs, initial=0)
    step = max(1, int(round(fs / 12.5)))
    f = fs / step
    odd = lambda sec: 2 * int(sec * f / 2) + 1  # noqa: E731
    base = uniform_filter1d(median_filter(v[::step], size=odd(6.4), mode="nearest"), odd(4.0), mode="nearest")
    return v - np.interp(np.arange(len(v)), np.arange(len(base)) * step, base)


def lift_phase(a_f, vel, a, b, conc, fs):
    """The lifting phase inside samples [a, b): (velocity, lifting slice, start, end) or None.

    The bar stands still where it turns: speed is integrated from one turning point to the next,
    over the lifting phase only, which is too short (~1 s) to drift. a_f: smoothed upward
    acceleration; vel: drift_free_velocity, which says where the turning points are. conc: +1
    lifting moves the wrist up, -1 down.

    Check that needs no reference device: heavier must be slower. Speed vs weight over the 63
    checked barbell sets (2026-12-27): see docs/IMPROVING.md, "Which way is up".
    """
    c = conc * vel
    k = a + int(np.argmax(c[a:max(b, a + 1)]))
    s = e = k
    while s > 0 and c[s - 1] > 0:
        s -= 1
    while e < len(c) - 1 and c[e + 1] > 0:
        e += 1
    if e - s < 0.25 * fs:
        return None
    v = cumulative_trapezoid(a_f[s:e + 1], dx=1 / fs, initial=0)
    v = v - np.linspace(0, v[-1], len(v))
    c = conc * v
    j = int(np.argmax(c))
    thr = 0.05 * max(c[j], 1e-6)
    i0 = i1 = j
    while i0 > 0 and c[i0 - 1] > thr:
        i0 -= 1
    while i1 < len(c) - 1 and c[i1 + 1] > thr:
        i1 += 1
    return v, slice(i0, i1 + 1), s, e


def find_lifts(vel, conc, fs, a=0, b=None, still=0.06, rel=0.4, min_travel_m=0.12):
    """Peak sample of every lifting phase in [a, b): stretches of lifting speed that travel at
    least 12 cm and 40% of what the set's bigger lifts do."""
    c = conc * vel[a:b]
    e = np.flatnonzero(np.diff(np.r_[0, (c > still).astype(int), 0]))
    runs = [(i, j, c[i:j].sum() / fs) for i, j in zip(e[::2], e[1::2]) if j - i >= 0.25 * fs]
    if not runs:
        return []
    need = max(rel * np.percentile([r[2] for r in runs], 75), min_travel_m)
    return [a + i + int(np.argmax(c[i:j])) for i, j, travel in runs if travel >= need]


def _lowering_samples(vel, s, conc, still=0.06):
    """How long the weight was lowered right before a lift that starts at sample s."""
    c, i = conc * vel, s - 1
    while i > 0 and abs(c[i]) < still:           # pause at the bottom
        i -= 1
    end = i
    while i > 0 and c[i] < 0:
        i -= 1
    return end - i


def _chains(idx, prom, fs, min_len=3):
    """Group extrema into runs with regular spacing and similar amplitude."""
    if not len(idx):
        return []
    out, cur = [], [0]
    for i in range(1, len(idx)):
        dt = (idx[i] - idx[cur[-1]]) / fs
        ok = 0.8 <= dt <= 7.0 and 0.4 < prom[i] / prom[cur[-1]] < 2.5
        if ok and len(cur) >= 2:
            ok = 0.5 < dt / ((idx[cur[-1]] - idx[cur[-2]]) / fs) < 2.0
        if ok:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return [c for c in out if len(c) >= min_len]


def find_turnarounds(sig, fs, bouts=1, rel_prom=0.35, t0=None, t1=None, t=None,
                     extend=1, ext_prom=0.3, ext_gap=1.8):
    """Turnaround extrema (one per rep) of a rep signal whose turnaround is a *peak*.

    Keeps the longest regular chain(s): `bouts` chains for unilateral work,
    plus any chain within 4 s of a kept one (a re-grip mid-set). Then extends the
    kept reps by up to `extend` turnaround at each end with looser rules: a first rep
    out of the unrack or a slower last rep breaks the chain's regularity test, and
    used to be dropped (a systematic -1). The signal is reflect-padded so a
    turnaround right at the window edge can still be a peak.
    Measured 2026-11-06: RecoFit public data (127 strength sets, many people) exact
    15% -> 30%, within +-1 71% -> 75%, mean error -1.12 -> -0.73; Nov 1 sets consistent
    with the log 13 -> 16 of 22.
    t0/t1 restrict to turnarounds inside the set window.
    """
    n_pad = int(1.0 * fs)
    if len(sig) > 2 * n_pad + 2:
        s = np.r_[sig[n_pad:0:-1], sig, sig[-2:-n_pad - 2:-1]]
    else:
        s, n_pad = sig, 0
    pk, pr = find_peaks(s, prominence=1e-6, distance=int(0.7 * fs))
    prom = pr["prominences"]
    pk = pk - n_pad
    inside = (pk >= 0) & (pk < len(sig))
    pk, prom = pk[inside], prom[inside]
    if not len(pk):
        return np.array([], int)
    if t is not None and t0 is not None:
        keep = (t[pk] >= t0) & (t[pk] <= t1)
        pk, prom = pk[keep], prom[keep]
    if not len(pk):
        return np.array([], int)
    all_pk, all_prom = pk, prom
    big = prom >= rel_prom * np.percentile(prom, 85)
    pk, prom = pk[big], prom[big]
    ch = _chains(pk, prom, fs)
    if not ch:
        return np.array([], int)
    ch.sort(key=len, reverse=True)
    kept = ch[:bouts]
    for c in ch[bouts:]:
        if any(min(abs(pk[c[0]] - pk[k[-1]]), abs(pk[k[0]] - pk[c[-1]])) / fs < 4.0 for k in kept):
            kept.append(c)
    sel = sorted(int(pk[i]) for c in kept for i in c)
    if extend and len(sel) >= 3:
        per = np.median(np.diff(sel))
        prom_of = dict(zip(all_pk.tolist(), all_prom.tolist()))
        med = np.median([prom_of[p] for p in sel])
        for _ in range(extend):
            for side in (0, -1):
                ref = sel[side]
                cand = [p for p in all_pk.tolist()
                        if (p < ref if side == 0 else p > ref)
                        and 0.5 * per <= abs(p - ref) <= ext_gap * per and prom_of[p] >= ext_prom * med]
                if cand:
                    sel = sorted(sel + [min(cand, key=lambda p: abs(p - ref))])
    return np.array(sel, int)


@dataclass
class RepMetrics:
    n: int
    t_turn: float          # time of the turnaround (s, recording clock)
    t_start: float         # rest point before
    t_end: float           # rest point after
    mean_velocity: float   # mean |v| while lifting (m/s), vertical
    peak_velocity: float   # peak |v| while lifting (m/s)
    rom: float             # travel of the counted cycle (m): what the counting rules look at
    lift_rom: float        # travel of the lifting phase (m)
    concentric_s: float    # time spent lifting
    eccentric_s: float     # time spent lowering before it
    rep_s: float           # rest->rest duration
    rotation_deg: float    # peak-to-peak forearm rotation (gravity-vector swing)
    ok: bool = True        # False = the cycle looks unlike the rest of the set (may not be a rep)
    speed_ok: bool = True  # False = its speed can't be trusted


def _rep_velocity(a_up, fs, conc):
    """ZUPT both ends + linear de-drift; return v, concentric lobe slice, eccentric length."""
    v = cumulative_trapezoid(a_up, dx=1 / fs, initial=0)
    v = v - np.linspace(0, v[-1], len(v))
    s = conc * v
    k = int(np.argmax(s))
    thr = 0.05 * max(s[k], 1e-6)
    lo = k
    while lo > 0 and s[lo - 1] > thr:
        lo -= 1
    hi = k
    while hi < len(s) - 1 and s[hi + 1] > thr:
        hi += 1
    ecc = int(np.sum(-s > thr))
    return v, slice(lo, hi + 1), ecc


def profile_for(exercise, placement="wrist"):
    """Exercise profile adjusted for where the sensor sits.

    Profiles are written for a wrist-worn sensor. On the bar (or a bar clip) the
    sensor moves with the load and doesn't rotate with the forearm, so every lift
    is counted from vertical position.
    """
    prof = dict(PROFILES.get(exercise, PROFILES["auto"]))
    if placement == "bar" and prof["channel"] in ("gx", "gy", "gz"):
        prof["channel"] = "pos"
    return prof


FLOOR_K = 20          # a floor contact: jolt in vertical acceleration > 20x the session median
FLOOR_POST_S = 2.0    # ...looked for until 2 s after the window (the last rep's touch-down)
FLOOR_MERGE_S = 1.0   # jolts closer than this are one contact
FLOOR_SETTLE = 0.6    # a contact < 0.6 x the median spacing after a stronger one = bar settling
_JOLT_MED = {}


def _session_jolt(data):
    key = (id(data), len(data["t"]))
    if key not in _JOLT_MED:
        a_up = vertical_acceleration(data["acc"], data["grav"])
        j = np.abs(np.diff(a_up, prepend=a_up[0]))
        _JOLT_MED.clear()
        _JOLT_MED[key] = (j, float(np.median(j)) + 1e-9)
    return _JOLT_MED[key]


def floor_contacts(data, t0, t1, post=FLOOR_POST_S):
    """Times of the bar touching the floor in [t0, t1 + post] (floor lifts, known window).

    Every deadlift rep ends with a sharp jolt as the plates land: the purple ticks of the
    review overview. Counting them is far steadier than counting position cycles, which
    split slow heavy pulls (measured 2026-11-29 on the 17 checked deadlift sets of 4
    workouts: exact 3 -> 9 of 17, mean error 1.41 -> 0.47 reps, parameters fixed, not
    searched: the overview's own 20x threshold, 1 s merge, 0.6 settle). Windows drawn by
    hand end before the final touch-down (all 5 on Nov 14), hence the 2 s look-ahead.
    """
    j, med = _session_jolt(data)
    t = data["t"]
    m = np.flatnonzero((t >= t0) & (t <= t1 + post) & (j > FLOOR_K * med))
    ev = []                                   # [first t, last t, peak]
    for k in m:
        if ev and t[k] - ev[-1][1] <= FLOOR_MERGE_S:
            ev[-1][1] = t[k]
            ev[-1][2] = max(ev[-1][2], j[k])
        else:
            ev.append([t[k], t[k], j[k]])
    if len(ev) >= 3:
        sp = float(np.median(np.diff([e[0] for e in ev])))
        keep = [ev[0]]
        for e in ev[1:]:
            if e[0] - keep[-1][0] >= FLOOR_SETTLE * sp:
                keep.append(e)
            elif e[2] > keep[-1][2]:
                keep[-1] = e
        ev = keep
    return [float(e[0]) for e in ev]


def counted_reps(res, n_bouts=1):
    """The single rep count for a set: floor contacts for floor lifts when >= 2 were
    found, otherwise every detected cycle."""
    fr = res.get("floor_reps")
    return fr if fr is not None and fr >= 2 and n_bouts == 1 else len(res["reps"])


def analyze_set(data, t0, t1, exercise, fs=100.0, placement="wrist", profile=None, extend=1,
                ghost_bottom=True, upright=True, speeds=True):
    """Count reps and compute per-rep kinematics for one set window.

    data: dict with t, acc, grav (m/s^2, N x 3) and optional gyro (rad/s, N x 3).
    exercise: PROFILES key.
    profile: optional full profile dict (e.g. a personal one from vbt.personal)
             overriding the generic profile for this exercise.
    extend:  turnarounds to add at each end of the rep chain with looser rules (see
             find_turnarounds). Right when the window is known to be the set (a log or
             checked windows); sensor-only discovery uses 0, since there the loose ends
             pick up setup motion (Nov 1 readiness 36% -> 27% with it on).
    upright: honour the profile's `upright` (bench). Off where sets are still being searched
             for: the aligner and sensor-only mode were tuned on the other signal, and lose
             sets with it (recall 0.973 -> 0.945, IoU 0.848 -> 0.789, 2026-12-27).
    speeds: measure each rep's speed. Off while searching, where only counts matter.
    ghost_bottom: ghost-cycle rejection also for GHOST_BOTTOM_LIFTS (deadlift). Off only
             when building personal evidence (see vbt.personal.build_evidence).
    """
    prof = dict(profile) if profile else profile_for(exercise, placement)
    upright = upright and prof.get("upright", False)
    d = resample(data, t0, t1, fs)
    t, acc, grav = d["t"], d["acc"], d["grav"]
    g_hat = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    a_up = vertical_acceleration(acc, grav)
    height = position(a_up, fs)
    pos = height if upright else -height        # see counting_signal
    signals = {"pos": pos}
    # rotation-counted reps follow the fast orientation when the source has one
    # (accelerometer-only sensors), otherwise gravity
    o_hat = d["orient"] / np.linalg.norm(d["orient"], axis=1, keepdims=True) if "orient" in d else g_hat
    for i, ax in enumerate("xyz"):
        signals["g" + ax] = _bp(o_hat[:, i], fs, 0.1, 2.0)
    if prof["channel"] == "auto":
        # unknown exercise: the channel + rest polarity with the longest regular run wins
        best = None
        for name, sig in signals.items():
            for rest in ("top", "bottom"):
                ts = -1 if rest == "top" else 1
                tr = find_turnarounds(ts * sig / (np.std(sig) + 1e-12), fs, bouts=prof["bouts"],
                                      t0=t0, t1=t1, t=t, extend=extend)
                if best is None or len(tr) > len(best[2]):
                    best = (name, rest, tr)
        channel, rest, turns = best
        turn_sign = -1 if rest == "top" else 1
        chan = signals[channel]
    else:
        channel, rest = prof["channel"], prof["rest"]
        chan = signals[channel]
        # turnaround = the extreme opposite the rest point
        turn_sign = -1 if rest == "top" else 1
        turns = find_turnarounds(turn_sign * chan / (np.std(chan) + 1e-12), fs,
                                 bouts=prof["bouts"], t0=t0, t1=t1, t=t, extend=extend)
    a_f = _lp(a_up, fs, 6.0)
    vel = drift_free_velocity(a_up, fs) if speeds else None
    reps, travel_v, lifts = [], [], []
    if len(turns):
        per = np.median(np.diff(turns)) if len(turns) > 1 else int(2.5 * fs)
        rest_sig = -turn_sign * chan
        bounds = []
        for i, k in enumerate(turns):
            lo = turns[i - 1] if i > 0 and turns[i] - turns[i - 1] < 1.8 * per else max(0, k - int(per))
            hi = turns[i + 1] if i + 1 < len(turns) and turns[i + 1] - k < 1.8 * per \
                else min(len(t) - 1, k + int(per))
            s = lo + int(np.argmax(rest_sig[lo:k + 1]))
            e = k + int(np.argmax(rest_sig[k:hi + 1]))
            bounds.append((s, k, e))
        if speeds:
            lifts = find_lifts(vel, prof["conc"], fs, max(0, bounds[0][0] - int(0.3 * per)),
                               bounds[-1][2] + int(0.3 * per))
        for n, (s, k, e) in enumerate(bounds, 1):
            if e - s < int(0.4 * fs):
                continue
            # the cycle's travel, on the signal it was counted on: for the counting rules only
            v, cl, _ = _rep_velocity(a_f[s:e + 1] if upright else -a_f[s:e + 1], fs, prof["conc"])
            vc = np.abs(v[cl])
            travel_v.append(float(vc.mean()))
            rom = float(np.trapezoid(vc, dx=1 / fs))
            # each lift belongs to one cycle: the first one it falls into and that has none yet
            near = [p for p in lifts if s - 0.3 * per <= p <= e + 0.3 * per]
            lift = lift_phase(a_f, vel, near[0], near[0] + 1, prof["conc"], fs) if near else None
            lifts = [p for p in lifts if p > near[0]] if near else lifts
            lv, lowering = np.zeros(1), 0
            if lift:
                w, cl, i0, _ = lift
                lv, lowering = np.abs(w[cl]), _lowering_samples(vel, i0, prof["conc"])
            ang = np.degrees(np.arccos(np.clip(g_hat[s:e + 1] @ g_hat[s:e + 1].mean(0)
                                               / np.linalg.norm(g_hat[s:e + 1].mean(0)), -1, 1)))
            reps.append(RepMetrics(
                n=n, t_turn=float(t[k]), t_start=float(t[s]), t_end=float(t[e]),
                mean_velocity=float(lv.mean()), peak_velocity=float(lv.max()),
                rom=rom, lift_rom=float(np.trapezoid(lv, dx=1 / fs)),
                concentric_s=len(lv) / fs if lift else 0.0, eccentric_s=lowering / fs,
                rep_s=(e - s) / fs, rotation_deg=float(np.ptp(ang)), speed_ok=bool(lift)))
    ghost_ok = rest == "top" or (ghost_bottom and exercise in GHOST_BOTTOM_LIFTS)
    if GHOST_ROM and channel == "pos" and ghost_ok and prof["bouts"] == 1 and len(reps) >= 4:
        # A slow rep (>= ~4 s, heavy squats and deadlifts) sits at the low edge of the
        # position band-pass, which splits it into the real cycle and a "ghost" cycle
        # with no vertical travel (measured 2026-11-14: 0.6-0.8 m vs 0.00-0.01 m,
        # alternating). Cycles with almost no travel next to real ones are not reps.
        # Only for lifts resting at the top (the ghost is the standing pause) and reps
        # >= 3 s apart. Nov 14 exact counts 7 -> 12 of 21; Nov 1 and RecoFit unchanged.
        # A 10% threshold cost one RecoFit set.
        # Deadlift (rests at the bottom) added 2026-11-22 with 13 checked sets over 3 days:
        # heavy pulls (110-120 kg) split into ghosts too, and the inflated counts made
        # log-guided detection miss both heavy sets on Nov 14 and Nov 22. Recall
        # 94.0 -> 100%, IoU 0.756 -> 0.800, deadlift rep MAE 1.9 -> 1.3; cost: one Nov 14
        # set 5 -> 4. Other rest-at-bottom lifts stay excluded (no evidence yet).
        ref = float(np.percentile([r.rom for r in reps], 75))
        real = [r for r in reps if r.rom >= GHOST_ROM * ref]
        slow = len(real) >= 3 and float(np.median(np.diff([r.t_turn for r in real]))) >= GHOST_MIN_PERIOD_S
        if slow and len(real) < len(reps):
            travel_v = [v for r, v in zip(reps, travel_v) if r.rom >= GHOST_ROM * ref]
            reps = real
            for n, r in enumerate(reps, 1):
                r.n = n
            turns = np.array([int(np.argmin(np.abs(t - r.t_turn))) for r in reps], int)
    if len(reps) >= 3:
        rom = np.median([r.rom for r in reps])
        mvm = np.median(travel_v)
        for r, tv in zip(reps, travel_v):
            r.ok = bool(0.5 * rom <= r.rom <= 1.8 * rom and tv >= 0.5 * mvm)
        seen = [r for r in reps if r.speed_ok] or reps
        lrom, lmv = np.median([r.lift_rom for r in seen]), np.median([r.mean_velocity for r in seen])
        for r in reps:
            # never dropped for being slow: a grinding last rep is the one that matters
            r.speed_ok = bool(r.speed_ok and 0.5 * lrom <= r.lift_rom <= 1.8 * lrom and r.mean_velocity <= 2.5 * lmv)
    out = {"exercise": exercise, "channel": channel, "rest": rest, "t": t, "pos": pos, "height": height,
           "chan": chan, "a_up": a_f,
           "turns": turns, "reps": [asdict(r) for r in reps], "rep_count": len(reps)}
    if prof.get("floor") and extend and "acc" in data and "grav" in data:
        # Only with a known window (log, checked set). In sensor-only discovery (extend=0)
        # the window is a whole motion block with setup and plate jolts: counting over it
        # cost readiness 29.3 -> 23.2%, and over the rep chain alone it fixed 3 deadlift
        # sets and broke 3 (2026-11-29), so cycles stay the count there.
        out["floor_reps"] = len(floor_contacts(data, t0, t1))
    good = [r for r in reps if r.speed_ok]
    if good:
        mv = np.array([r.mean_velocity for r in good])
        if prof["bouts"] > 1:
            loss = None   # unilateral bouts alternate legs; loss is per-leg, not per-set
        else:
            # fastest rep vs mean of the last 2 (standard VBT velocity loss,
            # averaged at the end to damp one noisy rep)
            best, last = mv.max(), mv[-2:].mean()
            loss = float(100 * (best - last) / best)
        out.update(best_mean_velocity=float(mv.max()), velocity_loss_pct=loss,
                   mean_velocity=float(mv.mean()),
                   tut_s=float(sum(r.rep_s for r in reps)),
                   active_span_s=float(reps[-1].t_end - reps[0].t_start))
    return out


SHAPE_POINTS = 12


def rep_shape(data, reps, fs=25.0, n=SHAPE_POINTS):
    """Average time-normalised rep: what one rep looks like, independent of speed.

    Per rep (rest point to rest point, clean reps only), sampled at n points:
    height normalised by the rep's range (shape, not size), gravity direction minus
    its rep mean (the forearm's rotation pattern), and rotation rate / 3 rad/s.
    Returns a list of 7*n floats, or None without reps.

    Tested on 2026-11-01 (each set hidden, every exercise tried as the explanation):
    adding this to the 16 summary features named 21/22 sets vs 20/22 without, at any
    weight from 0.25 up; rhythm features (concentric/eccentric share) made it worse.
    """
    ok = [r for r in reps if r["ok"]] or list(reps)
    if not ok:
        return None
    d = resample(data, ok[0]["t_start"] - 2, ok[-1]["t_end"] + 2, fs, pad=0)
    t = d["t"]
    g = d["grav"] / np.linalg.norm(d["grav"], axis=1, keepdims=True)
    p = counting_signal(vertical_acceleration(d["acc"], d["grav"]), fs)
    w = d.get("gyro", np.zeros_like(g))
    curves = []
    for r in ok:
        q = np.linspace(r["t_start"], r["t_end"], n)
        pp = np.interp(q, t, p)
        pp = (pp - pp[0]) / (np.ptp(pp) + 1e-3)
        gg = np.column_stack([np.interp(q, t, g[:, i]) for i in range(3)])
        gg = gg - gg.mean(0)
        ww = np.column_stack([np.interp(q, t, w[:, i]) for i in range(3)]) / 3.0
        curves.append(np.r_[pp, gg.T.ravel(), ww.T.ravel()])
    return [round(float(v), 4) for v in np.mean(curves, 0)]


FEATURES = ["g_x", "g_y", "g_z", "g_std_x", "g_std_y", "g_std_z", "rot_range_deg",
            "gyro_rms_x", "gyro_rms_y", "gyro_rms_z", "gyro_dom_frac",
            "a_vert_rms", "a_horiz_rms", "vert_ratio", "rom_cm", "period_s"]
FEATURE_GROUPS = {"orientation": FEATURES[:3],
                  "rotation": FEATURES[3:11],
                  "translation": FEATURES[11:]}


def set_features(data, t0, t1, fs=50.0):
    """Exercise-agnostic motion signature of [t0, t1] (watch frame)."""
    d = resample(data, t0, t1, fs, pad=0.0)
    acc, grav = d["acc"], d["grav"]
    g_hat = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    gm = g_hat.mean(0)
    gm_u = gm / np.linalg.norm(gm)
    ang = np.degrees(np.arccos(np.clip(g_hat @ gm_u, -1, 1)))
    a_up = vertical_acceleration(acc, grav)
    a_h = acc - a_up[:, None] * g_hat          # remove vertical component
    gyro = d.get("gyro", np.zeros_like(acc))
    grms = np.sqrt((gyro ** 2).mean(0))
    pos = position(a_up, fs)
    # dominant period from autocorrelation of the position
    x = pos - pos.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = int(0.8 * fs), min(len(ac) - 1, int(7 * fs))
    period = (lo + int(np.argmax(ac[lo:hi]))) / fs if hi > lo else np.nan
    vr, hr = np.sqrt((a_up ** 2).mean()), np.sqrt((np.linalg.norm(a_h, axis=1) ** 2).mean())
    return {"g_x": gm[0], "g_y": gm[1], "g_z": gm[2],
            "g_std_x": g_hat[:, 0].std(), "g_std_y": g_hat[:, 1].std(), "g_std_z": g_hat[:, 2].std(),
            "rot_range_deg": float(np.percentile(ang, 95) - np.percentile(ang, 5)),
            "gyro_rms_x": grms[0], "gyro_rms_y": grms[1], "gyro_rms_z": grms[2],
            "gyro_dom_frac": float(grms.max() / (grms.sum() + 1e-9)),
            "a_vert_rms": vr, "a_horiz_rms": hr, "vert_ratio": vr / (vr + hr + 1e-9),
            "rom_cm": float(100 * (np.percentile(pos, 95) - np.percentile(pos, 5))),
            "period_s": period}


def loso_classify(X, y, method="centroid", k=1):
    """Leave-one-set-out predictions with z-scored features (numpy only).

    method: "centroid" (nearest class mean) or "knn".
    Standardisation is fit on the training fold only.
    """
    X, y = np.asarray(X, float), np.asarray(y)
    pred = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z, z = (X[tr] - mu) / sd, (X[i] - mu) / sd
        if method == "centroid":
            labs = np.unique(y[tr])
            cents = np.array([Z[y[tr] == c].mean(0) for c in labs])
            pred.append(labs[np.argmin(((cents - z) ** 2).sum(1))])
        else:
            dist = ((Z - z) ** 2).sum(1)
            nn = y[tr][np.argsort(dist)[:k]]
            vals, cnt = np.unique(nn, return_counts=True)
            pred.append(vals[np.argmax(cnt)])
    pred = np.array(pred)
    return pred, float((pred == y).mean())
