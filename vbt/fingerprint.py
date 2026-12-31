"""Exercise fingerprints: a tiny database of what one rep of each of your sets looks like.

    python -m vbt.fingerprint build                    # refresh data/fingerprints.json
    python -m vbt.fingerprint match 2026-11-29 1520 1562   # what is this movement?
    python -m vbt.fingerprint check                    # honest accuracy, workout by workout

One fingerprint = the average rep of one checked set: 16 time steps x 7 channels
(where the forearm points, how it rotates, how fast it moves up and down), stored as
112 bytes plus the rep's duration. The whole database is one small text file, so a match is
a nearest-neighbour lookup that takes a few milliseconds and needs no training.

What makes it exact:
* tempo-free: a rep is stretched to 16 steps, so a slow and a fast squat look alike;
* start-free: prints are compared at their best circular shift, so it doesn't matter
  whether the rep was cut at the top or the bottom;
* exercise-free: a print is made without knowing the exercise (the older prototypes need
  the right exercise's rep signal first);
* every set is kept, not averaged per exercise: a new set only has to look like the
  three most similar ones, so different grips or machines can live side by side.

Measured 2026-12-27 on 104 checked sets of 5 workouts, the set's own workout always left
out of the database: exercise named 98/104 (prototypes: 86/104). All 6 misses are bar
pushdowns read as rope pushdowns, which are the same motion at the wrist.

The same prints judge single cycles: a re-rack or walk-out next to real reps looks nothing
like them (`edge_count`, `matching_runs`).

Prints come from checked sets only. `load(exclude=<session>)` leaves a workout out, so a
workout is never judged with its own sets.
"""
import argparse
import base64
import hashlib
import json
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, sosfiltfilt

from .core import vertical_acceleration
from .head_motion import (
    HEAD_FP_CHANNELS,
    HEAD_FP_STEP,
    has_head,
    head_channels,
    head_features,
    head_prior_penalty,
)
from .io import is_excluded
from .workout import PROFILES, canonical_name, exercise_key, same_exercise

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/sessions"
DB = ROOT / "data/fingerprints.json"
TRUSTED = ("manual", "reviewed")

FS = 25.0                 # the stored recordings' rate
POINTS = 16
CHANNELS = ("pose_x", "pose_y", "pose_z", "turn_x", "turn_y", "turn_z", "speed_up")
# stored value = channel x STEP, rounded into int8. Pose is a unit vector; rotation is in
# units of 2 rad/s and vertical speed of 0.5 m/s, so all seven weigh about the same.
STEP = np.array([120, 120, 120, 30, 30, 30, 30], float)
NEIGHBOURS = 3            # an exercise's distance = mean of its 3 most similar sets

# Edge cycles of racked barbell lifts (known window). Chosen on the other workouts each
# time: report counts exact 49 -> 63 of 99, 14 gained, 0 lost, no workout worse.
RACKED = ("bench", "squat", "ohp")
EDGE_FAR = 3.0            # an end cycle this many times further out than the set's median is no rep
EDGE_FLAGGED = 1.2        # ...or this many times, when its speed or travel is implausible too
# Sensor-only: a cycle counts as the exercise when it is within this many times the
# distance real sets keep from their own exercise on other days. Not sensitive: fully right
# 43 / 45 / 42 of 99 at 1.4 / 1.7 / 2.0.
CYCLE_LIMIT = 1.7
TRAVEL = (0.5, 1.6)       # a rep moves this many times the usual distance, or its speed is not trusted
BARBELL = ("bench", "squat", "deadlift", "ohp", "rdl")


# ------------------------------------------------------------------ signal -> print
@lru_cache(maxsize=None)
def _sos(lo, hi):
    band = (lo / (FS / 2), hi / (FS / 2)) if lo else hi / (FS / 2)
    return butter(2, band, "band" if lo else "low", output="sos")


def _filt(x, lo, hi):
    return sosfiltfilt(_sos(lo, hi), x, axis=0)


def usable(data, placement="wrist"):
    """Prints describe a wrist with a gyroscope; anything else can't be compared to them."""
    return placement == "wrist" and data.get("gyro") is not None and len(data["t"]) > 10 * FS


def channels(data):
    """Whole recording -> (time, N x 7 channels) on a uniform 25 Hz clock."""
    t = data["t"]
    tu = np.arange(t[0], t[-1], 1 / FS)

    def on_clock(a):
        return np.column_stack([np.interp(tu, t, a[:, i]) for i in range(3)])
    grav = on_clock(data["grav"])
    pose = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    up = vertical_acceleration(on_clock(data["acc"]), grav)
    speed = _filt(cumulative_trapezoid(_filt(up, 0.15, 3.0), dx=1 / FS, initial=0), 0.15, 3.0)
    return tu, np.column_stack([_filt(pose, 0, 3.0), _filt(on_clock(data["gyro"]), 0, 3.0) / 2.0, speed / 0.5])


def _period(x, lo=1.0, hi=8.0, frac=0.8):
    """Samples per rep: the shortest lag at which all channels repeat nearly as well as they ever do."""
    y = x - x.mean(0)
    n = len(y)
    m = min(int(hi * FS), int(0.6 * n))
    if m <= int(lo * FS) + 2:
        return None
    size = 1 << int(np.ceil(np.log2(2 * n)))
    ac = np.fft.irfft((np.abs(np.fft.rfft(y, size, axis=0)) ** 2).sum(1), size)[:m]
    c = np.r_[0, np.cumsum((y ** 2).sum(1))]
    k = np.arange(m)
    r = ac / (np.sqrt(c[n - k] * (c[n] - c[k])) + 1e-9)
    peaks = [i for i in range(int(lo * FS), m - 1) if r[i] >= r[i - 1] and r[i] > r[i + 1]]
    top = max((r[i] for i in peaks), default=0.0)
    if top <= 0:
        return None
    return next(i for i in peaks if r[i] >= frac * top)


def fingerprint(x):
    """The average rep in a window. x: channels inside it (n x 7).

    Finds the rep length, takes the rep-long piece that repeats best as a seed and averages
    the pieces that look like it, so setup motion at the ends doesn't blur the print.
    Returns {"shape": 16 x 7 array, "period_s"} or None when nothing repeats.
    """
    d = _period(x)
    n = len(x)
    if d is None or n < 2 * d:
        return None
    starts = np.arange(n - d)
    pos = starts[:, None] + np.linspace(0, d, POINTS, endpoint=False)[None]
    i0 = pos.astype(int)
    f = (pos - i0)[..., None]
    pieces = (x[i0] * (1 - f) + x[np.minimum(i0 + 1, n - 1)] * f).reshape(len(starts), -1)
    energy = (pieces ** 2).sum(1)
    if len(starts) > d:
        seed = int(np.argmin(((pieces[:-d] - pieces[d:]) ** 2).sum(1)))
    else:
        seed = 0
    rep = pieces[seed]
    for _ in range(3):
        far = np.sqrt(np.maximum(energy - 2 * pieces @ rep + rep @ rep, 0) / pieces.shape[1])
        keep, used = [], np.zeros(len(starts), bool)
        for i in np.argsort(far):
            if used[i]:
                continue
            keep.append(i)
            used[max(0, i - int(0.7 * d)):i + int(0.7 * d) + 1] = True
            if len(keep) >= max(2, int(0.8 * n / d)):
                break
        limit = 1.8 * np.median(far[keep]) + 1e-6
        rep = pieces[[i for i in keep if far[i] <= limit]].mean(0)
    return {"shape": rep.reshape(POINTS, -1), "period_s": d / FS}


def height(shape, period_s, points=48):
    """Height of the wrist through one rep (m, mean 0) from a print's vertical speed."""
    v = np.asarray(shape)[:, 6] * 0.5
    h = np.fft.rfft(v)
    k = np.arange(1, len(h))
    h[0] = 0                                                # a rep ends where it began
    h[1:] /= 2j * np.pi * k / period_s                      # integrate exactly, as a periodic signal
    return np.fft.irfft(h, points) * points / len(v)


def window_print(ch, t0, t1):
    """Fingerprint of [t0, t1] given `channels(data)`."""
    t, x = ch
    return fingerprint(x[(t >= t0) & (t <= t1)])


def window_print_with_head(ch, head_ch, t0, t1):
    """Synchronized wrist (16x7) + AirPods (16x4) fingerprint over [t0, t1]."""
    t, x = ch
    m = (t >= t0) & (t <= t1)
    xw = x[m]
    if head_ch is None:
        return fingerprint(xw)
    xh = head_ch[m]
    d = _period(xw)
    n = len(xw)
    if d is None or n < 2 * d or len(xh) != n:
        return fingerprint(xw)
    starts = np.arange(n - d)
    pos = starts[:, None] + np.linspace(0, d, POINTS, endpoint=False)[None]
    i0 = pos.astype(int)
    f = (pos - i0)[..., None]
    pieces_w = (xw[i0] * (1 - f) + xw[np.minimum(i0 + 1, n - 1)] * f).reshape(len(starts), -1)
    pieces_h = (xh[i0] * (1 - f) + xh[np.minimum(i0 + 1, n - 1)] * f).reshape(len(starts), -1)
    energy = (pieces_w ** 2).sum(1)
    seed = int(np.argmin(((pieces_w[:-d] - pieces_w[d:]) ** 2).sum(1))) if len(starts) > d else 0
    rep = pieces_w[seed]
    chosen = [seed]
    for _ in range(3):
        far = np.sqrt(np.maximum(energy - 2 * pieces_w @ rep + rep @ rep, 0) / pieces_w.shape[1])
        keep, used = [], np.zeros(len(starts), bool)
        for i in np.argsort(far):
            if used[i]:
                continue
            keep.append(i)
            used[max(0, i - int(0.7 * d)):i + int(0.7 * d) + 1] = True
            if len(keep) >= max(2, int(0.8 * n / d)):
                break
        limit = 1.8 * np.median(far[keep]) + 1e-6
        chosen = [i for i in keep if far[i] <= limit] or keep
        rep = pieces_w[chosen].mean(0)
    hrep = pieces_h[chosen].mean(0).reshape(POINTS, len(HEAD_FP_CHANNELS))
    return {"shape": rep.reshape(POINTS, -1), "head_shape": hrep, "period_s": d / FS}


def encode(shape):
    return base64.b64encode(np.clip(np.round(shape * STEP), -127, 127).astype(np.int8).tobytes()).decode()


def decode(text):
    return np.frombuffer(base64.b64decode(text), np.int8).reshape(POINTS, len(CHANNELS)) / STEP


def encode_head(shape):
    return base64.b64encode(np.clip(np.round(shape * HEAD_FP_STEP), -127, 127).astype(np.int8).tobytes()).decode()


def decode_head(text):
    return np.frombuffer(base64.b64decode(text), np.int8).reshape(POINTS, len(HEAD_FP_CHANNELS)) / HEAD_FP_STEP


# ------------------------------------------------------------------ database
def _source_hash(d):
    """Changes when a session's windows or log change, or this module does."""
    h = hashlib.sha1(Path(__file__).read_bytes())
    for name in ("sets.json", "log.json"):
        if (Path(d) / name).exists():
            h.update((Path(d) / name).read_bytes())
    hp = Path(d) / "head_25hz.csv.gz"
    if hp.exists():
        h.update(f"head:{hp.stat().st_size}".encode())
    return h.hexdigest()[:12]


def _db_path(root):
    """The database belongs to a sessions folder: data/sessions -> data/fingerprints.json."""
    return Path(root).resolve().parent / "fingerprints.json"


def _read(path):
    try:
        return json.loads(Path(path).read_text()).get("sessions", {})
    except (OSError, ValueError):
        return {}


def refresh(root=SESSIONS, path=None):
    """Bring the database up to date with every checked workout. Returns the ids rebuilt."""
    from .pipeline import load_session, logged_sets        # lazy: pipeline imports this module
    path = Path(path or _db_path(root))
    old, new, rebuilt = _read(path), {}, []
    for sj in sorted(Path(root).glob("*/sets.json")):
        d = sj.parent
        if is_excluded(d) or json.loads(sj.read_text()).get("source") not in TRUSTED:
            continue
        src = _source_hash(d)
        if old.get(d.name, {}).get("source") == src:
            new[d.name] = old[d.name]
            continue
        _, meta, log, data = load_session(d.name, root)
        prints = []
        if usable(data, (meta.get("sensor_info") or {}).get("placement") or "wrist"):
            ch = channels(data)
            h_ch = head_channels(data["head"], ch[0]) if has_head(data) else None
            for i, (s, w) in enumerate(zip(logged_sets(log), json.loads(sj.read_text())["sets"]), 1):
                if w.get("skipped") or w.get("unsure") or w.get("t_start") is None:
                    continue
                use_h = h_ch is not None and has_head(data, w["t_start"], w["t_end"])
                p = window_print_with_head(ch, h_ch if use_h else None, w["t_start"], w["t_end"])
                if p:
                    item = {"set": i, "exercise": s["exercise"], "kg": s.get("kg"), "reps": s["reps"],
                            "period_s": round(p["period_s"], 2), "shape": encode(p["shape"])}
                    if p.get("head_shape") is not None:
                        item["head_shape"] = encode_head(p["head_shape"])
                    prints.append(item)
        new[d.name] = {"source": src, "prints": prints}
        rebuilt.append(d.name)
    if rebuilt or set(old) != set(new):
        head = {"about": "One fingerprint per checked set (vbt/fingerprint.py): the average rep, "
                         "16 steps x 7 channels, int8, base64. Rebuilt automatically.",
                "channels": CHANNELS, "step": STEP.tolist(), "points": POINTS}
        lines = ",\n".join(f' {json.dumps(s)}: {{"source": "{v["source"]}", "prints": [\n'
                           + ",\n".join("  " + json.dumps(p, ensure_ascii=False) for p in v["prints"]) + "\n ]}"
                           for s, v in new.items())
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(head, ensure_ascii=False)[:-1] + ', "sessions": {\n' + lines + "\n}}\n")
        os.replace(tmp, path)
    return rebuilt


class Library:
    """Fingerprints in memory, ready to compare. rows: (session, set, exercise, shape, period_s[, head_shape])."""

    def __init__(self, rows):
        self.rows = rows
        names = []                                          # one exercise, many app names
        for r in rows:
            if not any(same_exercise(n, r[2]) for n in names):
                names.append(canonical_name(r[2]))
        self.names = names
        self.label = np.array([self.name_for(r[2]) for r in rows])
        self.session = np.array([r[0] for r in rows])
        self.shape = np.array([r[3] for r in rows], float).reshape(len(rows), POINTS, len(CHANNELS))
        self._fft = np.fft.rfft(self.shape, axis=1)
        self._energy = (self.shape ** 2).sum((1, 2))
        self.has_head = np.array([len(r) > 5 and r[5] is not None for r in rows], bool)
        if self.has_head.any():
            self.head_shape = np.array([
                r[5] if (len(r) > 5 and r[5] is not None) else np.zeros((POINTS, len(HEAD_FP_CHANNELS)))
                for r in rows
            ], float)
            self._h_fft = np.fft.rfft(self.head_shape, axis=1)
            self._h_energy = (self.head_shape ** 2).sum((1, 2))
        else:
            self.head_shape = None
            self._h_fft = None
            self._h_energy = None
        self._limits = {}

    def __len__(self):
        return len(self.rows)

    def name_for(self, exercise):
        """This library's name for an exercise, or None when it has never seen it."""
        return next((n for n in self.names if same_exercise(n, exercise)), None)

    def _distances_and_shifts(self, shape, keep=slice(None)):
        f = np.conj(np.fft.rfft(shape, axis=0))
        corr = np.fft.irfft((f[None] * self._fft[keep]).sum(2), POINTS, axis=1)
        shift = corr.argmax(1)
        overlap = corr[np.arange(len(shift)), shift]
        d2 = (shape ** 2).sum() + self._energy[keep] - 2 * overlap
        return np.sqrt(np.maximum(d2, 0) / shape.size), shift

    def distances(self, shape, keep=slice(None), head_shape=None):
        """RMS difference to every stored print, each at its best circular shift."""
        if head_shape is None or not self.has_head.any():
            f = np.conj(np.fft.rfft(shape, axis=0))
            overlap = np.fft.irfft((f[None] * self._fft[keep]).sum(2), POINTS, axis=1).max(1)
            d2 = (shape ** 2).sum() + self._energy[keep] - 2 * overlap
            return np.sqrt(np.maximum(d2, 0) / shape.size)
        dw, shift = self._distances_and_shifts(shape, keep)
        h_mask = self.has_head[keep]
        if not h_mask.any():
            return dw
        fh = np.conj(np.fft.rfft(head_shape, axis=0))
        hcorr = np.fft.irfft((fh[None] * self._h_fft[keep]).sum(2), POINTS, axis=1)
        h_ov = hcorr[np.arange(len(shift)), shift]
        hd2 = (head_shape ** 2).sum() + self._h_energy[keep] - 2 * h_ov
        dh = np.sqrt(np.maximum(hd2, 0) / head_shape.size)
        return np.where(h_mask, 0.70 * dw + 0.30 * dh, dw)

    def rank(self, shape, keep=None, head_shape=None):
        """[(distance, exercise)], nearest first."""
        keep = np.ones(len(self), bool) if keep is None else keep
        d, lab = self.distances(shape, keep, head_shape=head_shape), self.label[keep]
        return sorted((float(np.sort(d[lab == c])[:NEIGHBOURS].mean()), str(c)) for c in set(lab))

    def limit(self, pct):
        """How far your real sets sit from their nearest exercise on other days (percentile)."""
        if pct not in self._limits:
            v = []
            for i in range(len(self)):
                other = self.session != self.session[i]
                if (self.label[other] == self.label[i]).any():
                    v.append(self.rank(self.shape[i], other)[0][0])
            self._limits[pct] = float(np.percentile(v, pct)) if len(v) >= 10 else 0.2
        return self._limits[pct]

    def travel(self, exercise):
        """How far the wrist moves in one rep of this exercise (m, median of its prints), or None."""
        name = self.name_for(exercise)
        v = [np.ptp(height(r[3], r[4])) for r, lab in zip(self.rows, self.label) if lab == name]
        return float(np.median(v)) if v else None

    def cycles(self, ch, reps, exercise):
        """Distance of every single cycle to one exercise's prints; None if it has none."""
        name = self.name_for(exercise)
        if name is None:
            return None
        t, x = ch
        keep, out = self.label == name, []
        for r in reps:
            q = np.linspace(r["t_start"], r["t_end"], POINTS, endpoint=False)
            c = np.column_stack([np.interp(q, t, x[:, i]) for i in range(x.shape[1])])
            out.append(float(np.sort(self.distances(c, keep))[:NEIGHBOURS].mean()))
        return out


# Distances with and without a head shape sit on different scales, so one AirPods workout among
# watch-only ones would favour or handicap whatever was trained that day.
MIN_HEAD_WORKOUTS = 2


def load(root=SESSIONS, exclude=None, path=None):
    """The library without session `exclude`, or None when it knows fewer than 2 exercises."""
    rows = [(sid, p["set"], p["exercise"], decode(p["shape"]), p["period_s"],
             decode_head(p["head_shape"]) if p.get("head_shape") else None)
            for sid, v in _read(path or _db_path(root)).items() if sid != exclude and not is_excluded(Path(root) / sid)
            for p in v["prints"]]
    if len({r[0] for r in rows if r[5] is not None}) < MIN_HEAD_WORKOUTS:
        rows = [(*r[:5], None) for r in rows]
    lib = Library(rows) if rows else None
    return lib if lib and len(lib.names) >= 2 else None


# ------------------------------------------------------------------ using it
def match(lib, ch, t0, t1, data=None):
    """What is the movement in [t0, t1]?

    Returns {"exercise": name or None, "verdict": "match" / "lookalike" / "unknown",
    "nearest": [(distance, exercise), ...]}. "lookalike": the wrist can't settle it, because
    the runner-up is nearly as close (rope and bar pushdown) or because the wrist hardly moves
    in this lift, so idling looks the same (leg curl). "unknown": further from
    everything stored than your own sets are from day to day. None when nothing repeats.
    """
    hf = head_features(data, t0, t1) if (data is not None and has_head(data, t0, t1)) else None
    if hf is not None:
        h_ch = head_channels(data["head"], ch[0])
        p = window_print_with_head(ch, h_ch, t0, t1)
    else:
        p = window_print(ch, t0, t1)
    if p is None:
        return None
    near = lib.rank(p["shape"], head_shape=p.get("head_shape"))
    if hf is not None:
        near = sorted((d + head_prior_penalty(hf, exercise_key(c), c), c) for d, c in near)
    d = near[0][0]
    if d > CYCLE_LIMIT * lib.limit(95):
        verdict = "unknown"
    elif (len(near) > 1 and near[1][0] <= 1.25 * d
          or not PROFILES[exercise_key(near[0][1])].get("visible", True)):
        verdict = "lookalike"
    else:
        verdict = "match"
    return {"exercise": None if verdict == "unknown" else near[0][1], "verdict": verdict, "nearest": near[:3]}


def edge_range(lib, ch, reps, exercise, key):
    """(first, last + 1): the cycles of a racked barbell set in a known window that are reps,
    without unrack and re-rack.

    At most one cycle per end is left out: when it is far from your stored reps of this
    exercise compared with the rest of the set, or somewhat far and flagged as implausible.
    None = no opinion (not a racked lift, too short, or never seen on another day).
    Only racked lifts: on cables and dumbbells there is nothing to rack, and the same rule
    there removed real reps (within +-1: 91 -> 84 of 99 when applied to every exercise).
    """
    if lib is None or key not in RACKED or len(reps) < 4:
        return None
    d = lib.cycles(ch, reps, exercise)
    if d is None:
        return None
    med = float(np.median(d))

    def odd(i):
        return d[i] > EDGE_FAR * med or (not reps[i]["ok"] and d[i] > EDGE_FLAGGED * med)
    first, end = 0, len(reps)
    if odd(end - 1):
        end -= 1
    if end > 3 and odd(0):
        first = 1
    return first, end


def edge_count(lib, ch, reps, exercise, key):
    """Rep count of a racked set without unrack and re-rack (see edge_range), or None."""
    r = edge_range(lib, ch, reps, exercise, key)
    return None if r is None else r[1] - r[0]


def real_reps(lib, ch, reps, exercise):
    """The cycles whose speed can be trusted: plausible, looking like your stored reps of this
    exercise (a re-rack or a stumble can read twice as fast as any rep) and moving about as far.

    The travel check matters for deadlifts: the plates hitting the floor upset the velocity
    integration, so the "lifting phase" can run 3 s and 1.4 m where the wrist really moves 0.55 m.
    Elsewhere it hardly ever applies."""
    d = lib.cycles(ch, reps, exercise) if lib and reps else None
    if not d:
        return [r for r in reps if r["ok"]]
    limit, far = CYCLE_LIMIT * lib.limit(95), lib.travel(exercise)
    return [r for r, x in zip(reps, d) if r["ok"] and x <= limit and TRAVEL[0] * far <= r["rom"] <= TRAVEL[1] * far]


def matching_runs(dist, limit):
    """[(first, last + 1), ...]: stretches of cycles within `limit`; one odd cycle inside is allowed."""
    ok = [x <= limit for x in dist]
    out, i = [], 0
    while i < len(ok):
        if not ok[i]:
            i += 1
            continue
        j = last = i
        while j < len(ok) and (ok[j] or (j + 1 < len(ok) and ok[j + 1])):
            if ok[j]:
                last = j
            j += 1
        out.append((i, last + 1))
        i = j
    return out


# ------------------------------------------------------------------ command line
def check(root=SESSIONS):
    """Name every stored set with its own workout left out. Rows: (session, set, true, guess, distance)."""
    lib = load(root)
    out = []
    for i, r in enumerate(lib.rows):
        other = lib.session != r[0]
        if (lib.label[other] == lib.label[i]).any():       # never seen before: can't be named
            d, guess = lib.rank(lib.shape[i], other)[0]
            out.append((r[0], r[1], str(lib.label[i]), guess, d))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vbt.fingerprint", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="refresh the database from the checked workouts")
    m = sub.add_parser("match", help="name the movement in a window of a stored recording")
    m.add_argument("sid")
    m.add_argument("start", type=float, help="recording seconds")
    m.add_argument("end", type=float)
    sub.add_parser("check", help="accuracy with each workout left out")
    a = ap.parse_args(argv)
    rebuilt = refresh()
    if a.cmd == "build":
        lib = load()
        print(f"{DB.relative_to(ROOT)}: {len(lib)} sets, {len(lib.names)} exercises, "
              f"{DB.stat().st_size / 1024:.0f} KB" + (f", rebuilt {', '.join(rebuilt)}" if rebuilt else ", up to date"))
        for name, n in Counter(lib.label.tolist()).most_common():
            print(f"  {n:3d}  {name}")
    elif a.cmd == "match":
        from .pipeline import load_session
        _, meta, _, data = load_session(a.sid)
        if not usable(data, (meta.get("sensor_info") or {}).get("placement") or "wrist"):
            print("needs a wrist recording with a gyroscope")
            return 1
        lib, ch = load(exclude=a.sid), channels(data)
        start = time.perf_counter()
        r = match(lib, ch, a.start, a.end)
        ms = 1000 * (time.perf_counter() - start)
        if r is None:
            print("no repeating movement in this window")
            return 1
        print(f"{r['verdict']}: {r['exercise'] or 'not in the database'}  ({ms:.0f} ms, {a.sid} itself left out)")
        for d, name in r["nearest"]:
            print(f"  {d:.3f}  {name}")
    else:
        rows = check()
        good = sum(t == g for _, _, t, g, _ in rows)
        print(f"named right {good}/{len(rows)} ({100 * good / len(rows):.0f}%), own workout left out")
        for (t, g), n in Counter((t, g) for _, _, t, g, _ in rows if t != g).most_common():
            print(f"  {n}x  {t} -> {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
