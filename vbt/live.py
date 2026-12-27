"""Live mode: name the exercise and count the reps while the set is still going on.

Everything else in vbt looks at a finished recording (zero-phase filters, whole-session
peak finding). This module sees one motion sample at a time and never looks ahead, so the
same algorithm can run on the watch (Swift port: ``apple/LiftEngine``). It uses no log.

How it works: the way a voice assistant spots a keyword.
* Each exercise is a "word": a chain of setup states, then the K phases of one of YOUR reps
  (looped once per rep), then finish states. Everything else you do in the gym (walking,
  loading plates, resting) is the background model.
* Training (`LiveModel.fit`) needs only checked set windows and rep counts. Each window is
  aligned to "setup, N reps, finish"; since N is known, the unrack, the first pull into
  position and the re-rack end up in the setup / finish states instead of being counted.
  That edge motion was the biggest rep error of the peak-based modes.
* Live (`LiveTracker.push`) a Viterbi step per sample keeps the best explanation of the
  motion so far. Rep boundaries come out as a by-product, so each rep's speed, range and
  shape are known the moment it ends.

    python -m vbt.live                     # score: each workout with a model from the others
    python -m vbt.live replay 2026-12-05   # what the watch would have shown, line by line
    python -m vbt.live export model.json   # model from every checked workout, for the watch
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter_zi

from .workout import PROFILES, _lp, analyze_set, drift_free_velocity, lift_phase, canonical_name, exercise_key, same_exercise

FS = 25.0            # input rate (the stored rate; the watch app resamples to it)
STEP = 2             # the model runs on every 2nd sample (12.5 Hz)
K = 10               # phases per rep
J = 2                # setup states, and as many finish states
ALPHA = 0.1          # how much one frame counts: neighbouring frames are not independent
N_BG = 32            # components of the background model
VAR_FLOOR = 0.01
ITERS = 6
FLANK_S = 5.0        # context around a training window for the setup / finish states
# log-penalties of the grammar. Not tuned to the decimal: 2026-12-27, four workouts, exact
# counts stay 52-53 of 82 for ENTER -4..-20, LEAVE 0..-5, LOOP -2..+1, ALPHA .1-.14, K 10-14.
# LOOP above 0 invites false sets (1 -> 22).
ENTER, LEAVE, LOOP = -8.0, -2.0, -0.5
TRANS = 0.5          # weight of the phase-to-phase probabilities. At full weight a rep costs so much
                     # more than standing still that the setup state can swallow a whole set (three
                     # pulldowns on 2026-12-05); within-1 counts 67 -> 71 of 82 on the first four workouts
MIN_REPS = 3
HOLD_S = 3.0         # a set is announced this long after its last rep
SPEED_WAIT_S = 1.0   # the speed needs the still point after the rep
SIDE_GAP_S = 12.0    # split squat / lunge: the other leg follows within this time
NEG = -1e18
G0 = 9.80665
FEATURES = ["g_x", "g_y", "g_z", "w_x", "w_y", "w_z", "v_up", "height", "log_a_horiz", "log_w"]


# ------------------------------------------------------------------ features (causal)
class _Biquad:
    """Direct-form II transposed second-order low-pass; state per channel."""

    def __init__(self, fc=3.0, fs=FS, n=1):
        self.b, self.a = butter(2, fc / (fs / 2))
        self.z = np.zeros((2, n))

    def __call__(self, x):
        y = self.b[0] * x + self.z[0]
        self.z[0] = self.b[1] * x - self.a[1] * y + self.z[1]
        self.z[1] = self.b[2] * x - self.a[2] * y
        return y


def _filters():
    """Coefficients of every filter used live, so other ports need no filter design."""
    out = {}
    for name, (b, a) in {"front_lp3": butter(2, 3.0 / (FS / 2)), "lp6": butter(4, 6.0 / (FS / 2), "low")}.items():
        out[name] = {"b": b.tolist(), "a": a.tolist(), "zi": lfilter_zi(b, a).tolist()}
    return out


class FrontEnd:
    """One raw sample in, one feature vector out. No look-ahead."""

    TAU = 1.2

    def __init__(self):
        self.lp = _Biquad(n=8)            # vertical acc, gyro xyz, gravity xyz, horizontal acc
        self.k = float(np.exp(-1 / (FS * self.TAU)))
        self.g0 = None
        self.v = self.v_slow = self.p = 0.0

    def __call__(self, acc, grav, gyro):
        """acc: user acceleration (m/s^2), grav: gravity (any scale), gyro: rad/s."""
        g = grav / (np.sqrt((grav ** 2).sum()) + 1e-12)
        if self.g0 is None:
            self.g0 = g.copy()
        up = float((acc * g).sum())                                  # see core.vertical_acceleration
        hor = float(np.sqrt(((acc - up * g) ** 2).sum()))
        f = self.lp(np.r_[up, gyro, g - self.g0, hor])
        self.v = self.k * self.v + f[0] / FS                         # leaky integral of acc
        self.v_slow = self.k * self.v_slow + (1 - self.k) * self.v
        v = self.v - self.v_slow
        self.p = self.k * self.p + v / FS                            # and of velocity
        return np.r_[f[4:7] + self.g0, f[1:4] / 2.0, v / 0.3, self.p / 0.2,
                     0.5 * np.log(max(f[7], -0.25) + 0.3),
                     0.5 * np.log(np.sqrt((f[1:4] ** 2).sum()) + 0.1)]


def features(data):
    """(t, X) for a whole recording at the model rate; identical to streaming it."""
    fe = FrontEnd()
    gyro = data.get("gyro")
    if gyro is None:
        gyro = np.zeros_like(data["acc"])
    X = np.array([fe(a, g, w) for a, g, w in zip(data["acc"], data["grav"], gyro)])
    return data["t"][::STEP], X[::STEP]


# ------------------------------------------------------------------ model
def _loglik(X, mu, var):
    return -0.5 * ((((X[:, None, :] - mu[None]) ** 2) / var[None]).sum(2) + np.log(var).sum(1)[None])


def _chain_viterbi(E, ls, ln):
    """Best path through a left-to-right chain that starts in state 0 and ends in the last
    or the one before it (a recording may stop right after the set)."""
    T, S = E.shape
    D = np.full(S, NEG)
    D[0] = E[0, 0]
    B = np.zeros((T, S), np.int8)
    for t in range(1, T):
        stay, step = D + ls, np.r_[NEG, (D + ln)[:-1]]
        B[t] = step > stay
        D = np.maximum(stay, step) + E[t]
    s = S - 1 if D[S - 1] >= D[S - 2] else S - 2
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        if t:
            s -= int(B[t, s])
    return path


def two_sided(key):
    return PROFILES.get(key, PROFILES["auto"])["bouts"] > 1


def wrist_visible(key):
    return PROFILES.get(key, PROFILES["auto"]).get("visible", True)


class LiveModel:
    """Your exercises as rep models plus a background model of everything else."""

    def __init__(self):
        self.ex, self.examples, self.bg = {}, {}, None

    # -- training
    @staticmethod
    def example(t, X, label, key, reps, t0, t1, rep_hint=None, lo=-np.inf, hi=np.inf):
        """One checked set. rep_hint: [(start, end), ...] rough rep times to start from;
        lo/hi: edges of the neighbouring sets, which the context must not reach into."""
        q = (t >= max(t0 - FLANK_S, lo)) & (t <= min(t1 + FLANK_S, hi))
        if not rep_hint:
            e = np.linspace(t0, t1, reps + 1)
            rep_hint = list(zip(e[:-1], e[1:]))
        return {"label": label, "key": key, "n": int(reps), "t": t[q], "X": X[q], "hint": rep_hint}

    @classmethod
    def fit(cls, examples, background):
        """examples: list of `example(...)`; background: feature rows outside any set."""
        from sklearn.mixture import GaussianMixture
        m = cls()
        g = GaussianMixture(N_BG, covariance_type="diag", reg_covar=VAR_FLOOR, random_state=0,
                            max_iter=60).fit(background)
        m.bg = {"w": np.log(g.weights_), "mu": g.means_, "var": g.covariances_}
        for e in examples:
            m.examples.setdefault(e["label"], []).append(e)
        for label in m.examples:
            m._train(label)
        return m

    def add(self, example):
        """Learn from one more set (a correction, or a new exercise shown once)."""
        self.examples.setdefault(example["label"], []).append(example)
        self._train(example["label"])

    def background_score(self, X):
        ll = _loglik(X, self.bg["mu"], self.bg["var"]) + self.bg["w"][None]
        mx = ll.max(1, keepdims=True)
        return ALPHA * (mx[:, 0] + np.log(np.exp(ll - mx).sum(1)))

    def _train(self, label):
        S = self.examples[label]
        key = S[0]["key"]
        sides = 2 if two_sided(key) else 1
        Q = K + 2 * J
        acc = [[] for _ in range(Q)]
        for s in [s for s in S if len(s["hint"]) == s["n"]] or S:
            for a, b in s["hint"]:
                k = np.flatnonzero((s["t"] >= a) & (s["t"] < b))
                if len(k) >= K:
                    for i, c in enumerate(np.array_split(k, K)):
                        acc[J + i].append(s["X"][c])
            a, b = s["hint"][0][0], s["hint"][-1][1]
            for off, k in ((0, np.flatnonzero((s["t"] >= a - 2) & (s["t"] < a))),
                           (J + K, np.flatnonzero((s["t"] >= b) & (s["t"] < b + 2)))):
                if len(k) >= J:
                    for i, c in enumerate(np.array_split(k, J)):
                        acc[off + i].append(s["X"][c])
        if not acc[J]:
            raise ValueError(f"no usable reps to learn {label!r} from")
        dur = np.full(Q, 3.0)
        dur[J:J + K] = max(np.mean([len(c) for c in acc[J]]), 1.05)
        mu, var = self._stats(acc)
        for _ in range(ITERS):
            acc, occ, reps, bouts = [[] for _ in range(Q)], np.zeros(Q), 0, 0
            for s in S:
                u = self._align(s, sides, mu, var, dur)
                for q in range(Q):
                    acc[q].append(s["X"][u == q])
                occ += np.bincount(u[u >= 0], minlength=Q)
                reps += s["n"] * sides
                bouts += sides
            mu, var = self._stats(acc, (mu, var))
            dur = np.maximum(occ / np.r_[[bouts] * J, [reps] * K, [bouts] * J], 1.05)
        self.ex[label] = {"key": key, "mu": mu, "var": var, "dur": dur, "n_sets": len(S)}

    @staticmethod
    def _stats(acc, old=None):
        rep = np.vstack([x for c in acc[J:J + K] for x in c]) if old is None else None
        mu, var = [], []
        for q, c in enumerate(acc):
            if sum(map(len, c)) < 3:             # a state nothing landed in keeps its old shape
                mu.append(old[0][q] if old else rep.mean(0))
                var.append(old[1][q] if old else rep.var(0) + VAR_FLOOR)
            else:
                c = np.vstack(c)
                mu.append(c.mean(0))
                var.append(c.var(0) + VAR_FLOOR)
        return np.array(mu), np.array(var)

    def _align(self, s, sides, mu, var, dur):
        """State of every frame (-1 = background) given that the set has exactly n reps."""
        R, bg = ALPHA * _loglik(s["X"], mu, var), self.background_score(s["X"])[:, None]
        bout = list(range(J)) + list(range(J, J + K)) * s["n"] + list(range(J + K, K + 2 * J))
        unit, cols = [-1], [bg]
        for _ in range(sides):
            unit += bout + [-1]
            cols += [R[:, bout], bg]
        unit = np.array(unit)
        ls = np.where(unit < 0, 0.0, TRANS * np.log(1 - 1 / dur)[unit])
        ln = np.where(unit < 0, 0.0, TRANS * np.log(1 / dur)[unit])
        return unit[_chain_viterbi(np.hstack(cols), ls, ln)]

    # -- storage (what the watch loads)
    def to_json(self):
        r = lambda a: np.round(np.asarray(a, float), 6).tolist()  # noqa: E731
        return {"format": "lift-telemetry live model 1", "features": FEATURES, "fs": FS, "step": STEP,
                "phases": K, "edge_states": J, "alpha": ALPHA, "enter": ENTER, "leave": LEAVE, "loop": LOOP, "trans": TRANS,
                "min_reps": MIN_REPS, "hold_s": HOLD_S, "side_gap_s": SIDE_GAP_S,
                "lag_s": LiveTracker.LAG_S, "speed_wait_s": SPEED_WAIT_S, "tau_s": FrontEnd.TAU, "filters": _filters(),
                "background": {k: r(v) for k, v in self.bg.items()},
                "exercises": [{"label": lb, "key": e["key"], "n_sets": e["n_sets"],
                               "concentric_up": PROFILES.get(e["key"], PROFILES["auto"])["conc"] > 0,
                               "has_speed": PROFILES.get(e["key"], PROFILES["auto"])["channel"] == "pos",
                               "two_sided": two_sided(e["key"]), "wrist_visible": wrist_visible(e["key"]),
                               "mu": r(e["mu"]), "var": r(e["var"]), "dur": r(e["dur"])}
                              for lb, e in self.ex.items()]}

    @classmethod
    def from_json(cls, d):
        m = cls()
        m.bg = {k: np.array(v) for k, v in d["background"].items()}
        m.ex = {e["label"]: {"key": e["key"], "mu": np.array(e["mu"]), "var": np.array(e["var"]),
                             "dur": np.array(e["dur"]), "n_sets": e["n_sets"]} for e in d["exercises"]}
        return m


# ------------------------------------------------------------------ the numbers of each rep
def rep_metrics(t, up, edges, key, n_curve=24):
    """Speed, range, tempo and shape of consecutive reps.

    t, up: upward acceleration (m/s^2) at FS around the reps. edges: the tracker's rep
    boundaries, one more than there are reps. Each stretch between two edges holds exactly one
    lifting phase; vbt.workout.lift_phase measures it, as in the reports. None for lifts where the
    wrist mostly turns (curls, pushdowns): vertical speed says little there; they get a tempo.
    """
    prof = PROFILES.get(key, PROFILES["auto"])
    n = len(edges) - 1
    if n < 1 or len(up) < 40 or prof["channel"] != "pos":
        return [None] * max(n, 0)
    vel, acc = drift_free_velocity(up, FS), _lp(up, FS, 6.0)
    ix = np.clip(np.searchsorted(t, edges), 0, len(t) - 1)
    out = []
    for a, b in zip(ix[:-1], ix[1:]):
        lift = lift_phase(acc, vel, int(a), int(b), prof["conc"], FS)
        if lift is None:
            out.append(None)
            continue
        v, on, s, e = lift
        c = np.abs(v[on])
        out.append({"t_start": round(float(t[s]), 2), "t_end": round(float(t[e]), 2),
                    "mean_velocity": round(float(c.mean()), 3), "peak_velocity": round(float(c.max()), 3),
                    "rom_m": round(float(np.trapezoid(c, dx=1 / FS)), 3), "lift_s": round(len(c) / FS, 2),
                    "curve": [round(float(x), 3)
                              for x in np.interp(np.linspace(0, len(v) - 1, n_curve), np.arange(len(v)), v)], "ok": True})
    return out


def trim_last(edges):
    """The last rep has no next one to end it, so holding the bar before the re-rack would
    count as part of it. Cap it at 1.5 x the set's usual rep."""
    if len(edges) < 4:
        return edges
    return edges[:-1] + [min(edges[-1], edges[-2] + 1.5 * float(np.median(np.diff(edges[:-1]))))]


def flag_implausible(reps):
    """Mark reps whose numbers can't be trusted (vbt.workout's rule): the rep counts, its
    speed doesn't. Travel far from the set's usual, or 2.5 x its usual speed (letting go of the
    pulldown bar). Never for being slow: a last rep at a third of the speed is a grinder, the
    one that says how hard the set was."""
    r = [x for x in reps if x]
    if len(r) >= 3:
        rom, v = np.median([x["rom_m"] for x in r]), np.median([x["mean_velocity"] for x in r])
        for x in r:
            x["ok"] = bool(0.5 * rom <= x["rom_m"] <= 1.8 * rom and x["mean_velocity"] <= 2.5 * v)
    return [x for x in r if x["ok"]]


def velocity_loss(good):
    """% drop from the fastest rep to the mean of the last two."""
    v = [r["mean_velocity"] for r in good]
    return round(100 * (max(v) - float(np.mean(v[-2:]))) / max(v), 1) if len(v) >= 3 and max(v) > 0 else None


# ------------------------------------------------------------------ tracker
class LiveTracker:
    """Feed motion samples, get events back.

    push(t, acc, grav, gyro) returns a list of
      {"event": "rep", "label", "n"}                      right after each rep (median 0.16 s)
      {"event": "speed", "label", "n", ...rep numbers}    SPEED_WAIT_S later, once the bar is still
      {"event": "set", "label", "reps", "bouts", "rest_s", ...}   HOLD_S after the last rep
      {"event": "set_update", ...}                        the other leg joined the last set
    `status` is what the watch face shows at any moment. `plan`: exercise names in today's
    routine (no reps needed). It limits the search to those kinds of lift and settles names the
    wrist can't tell apart: rope and bar pushdown are the same motion, but only one is planned.
    Lifts that leave the watch hand still (leg curl, leg press, pull-ups) are only looked for
    when planned: without that hint they were all 5 false sets of the first four workouts.
    """

    LAG_S = 0.08       # delay of the front-end filter: rep edges are this much earlier

    def __init__(self, model, plan=None, keep_s=300.0):
        self.m = model
        self.plan = list(plan) if plan is not None else None
        planned = {exercise_key(p) for p in self.plan or []}
        self.labels = [lb for lb, e in model.ex.items()
                       if (e["key"] in planned if self.plan is not None else wrist_visible(e["key"]))]
        if not self.labels:
            raise ValueError("the model knows none of the planned exercises")
        E = [model.ex[lb] for lb in self.labels]
        self.keys = [e["key"] for e in E]
        self.mu = np.stack([e["mu"] for e in E])
        self.var = np.stack([e["var"] for e in E])
        self.logdet = np.log(self.var).sum(2)
        dur = np.stack([e["dur"] for e in E])
        self.ls, self.ln = TRANS * np.log(1 - 1 / dur), TRANS * np.log(1 / dur)
        n, Q = dur.shape
        self.fe, self.i = FrontEnd(), 0
        self.D, self.Dbg = np.full((n, Q), NEG), 0.0
        # token of a path: (sets finished before, rep starts as linked list, reps begun, end of last rep)
        self.tok = np.full((n, Q), None, object)
        self.hist = None                             # finished sets on the background path
        self.buf_t, self.buf_up, self.keep = [], [], int(keep_s * FS)
        self.sets, self.done_until, self._shown = [], -np.inf, (None, 0)
        self._due = []                               # reps whose speed is still to be shown
        self.status = {"phase": "rest", "label": None, "reps": 0}

    def name(self, e):
        """What to call exercise e: its own name, or the planned lift of the same kind."""
        lb = self.labels[e]
        if self.plan is None or any(same_exercise(lb, p) for p in self.plan):
            return lb
        return next(p for p in self.plan if exercise_key(p) == self.keys[e])

    # -- one Viterbi step, tokens travel with the winning paths
    def _step(self, t, x):
        F, L = J, J + K - 1
        D, tok, n = self.D, self.tok, len(self.labels)
        stay = D + self.ls
        step = np.full(D.shape, NEG)
        step[:, 1:] = (D + self.ln)[:, :-1]
        move = step > stay
        new = np.where(move, step, stay)
        ntok = tok.copy()
        for e, q in zip(*np.nonzero(move)):
            k = tok[e, q - 1]
            if k is not None and q == F:
                k = (k[0], (t, None), 1, None)       # first rep begins
            elif k is not None and q == L + 1:
                k = (k[0], k[1], k[2], t)            # last rep ended
            ntok[e, q] = k
        loop = D[:, L] + self.ln[:, L] + LOOP
        enter = self.Dbg + ENTER
        for e in range(n):
            if loop[e] > new[e, F]:                  # rep done, next one begins
                k = tok[e, L]
                new[e, F], ntok[e, F] = loop[e], (k[0], (t, k[1]), k[2] + 1, None) if k else None
            if enter > new[e, 0]:
                new[e, 0], ntok[e, 0] = enter, (self.hist, None, 0, None)
        out = D[:, -1] + self.ln[:, -1] + LEAVE
        e = int(np.argmax(out))
        if out[e] > self.Dbg and tok[e, -1] is not None:
            k = tok[e, -1]
            self.Dbg, self.hist = out[e], (k[0], e, k[1], k[2], k[3])
        ll = -0.5 * ((((x[None, None] - self.mu) ** 2) / self.var).sum(2) + self.logdet)
        self.D = new + ALPHA * ll
        self.Dbg += float(self.m.background_score(x[None])[0])
        self.tok = ntok
        z = max(self.Dbg, float(self.D.max()))
        self.D -= z
        self.Dbg -= z

    def _edges(self, starts, end):
        """Rep boundaries; starts: linked list of rep start times, end: end of the last rep."""
        edges = [end]
        while starts is not None:
            edges.append(starts[0])
            starts = starts[1]
        return trim_last([x - self.LAG_S for x in edges[::-1]])

    def _numbers(self, edges, e):
        i0, i1 = np.searchsorted(self.buf_t, [edges[0] - 4, edges[-1] + 4])
        return rep_metrics(np.array(self.buf_t[i0:i1]), np.array(self.buf_up[i0:i1]), edges, self.keys[e])

    def push(self, t, acc, grav, gyro):
        acc, grav, gyro = np.asarray(acc, float), np.asarray(grav, float), np.asarray(gyro, float)
        x = self.fe(acc, grav, gyro)
        self.buf_t.append(float(t))
        self.buf_up.append(float(acc @ grav) / (np.linalg.norm(grav) + 1e-12))
        if len(self.buf_t) > 2 * self.keep:
            self.buf_t, self.buf_up = self.buf_t[-self.keep:], self.buf_up[-self.keep:]
        self.i += 1
        if (self.i - 1) % STEP:
            return []
        self._step(float(t), x)
        return self._events(float(t))

    def _events(self, t):
        ev = []
        while self._due and t >= self._due[0][0]:
            _, starts, end, e, n = self._due.pop(0)
            r = self._numbers(self._edges(starts, end), e)[-1]
            if r:
                ev.append({"event": "speed", "t": round(t, 2), "label": self.name(e), "n": n, **r})
        if self.Dbg >= self.D.max():                 # background is the best explanation
            fresh, h = [], self.hist
            while h is not None and h[4] is not None and h[4] > self.done_until:
                fresh.append(h)
                h = h[0]
            for h in reversed(fresh):
                if h[3] < MIN_REPS:
                    if t - h[4] >= HOLD_S:
                        self.done_until = h[4]
                elif t - h[4] >= HOLD_S:
                    ev.append(self._finish(h))
                    self.done_until = h[4]
            last = self.sets[-1]["t_end"] if self.sets else None
            self.status = {"phase": "rest", "label": None, "reps": 0,
                           "rest_s": round(t - last, 1) if last is not None else None}
            self._shown = (None, 0)
            return ev
        e, q = np.unravel_index(int(np.argmax(self.D)), self.D.shape)
        k = self.tok[e, q]
        if k is None or q < J:
            self.status = {"phase": "setup", "label": self.name(e), "reps": 0}
            return ev
        done = k[2] if q >= J + K else k[2] - 1       # the rep in progress doesn't count yet
        self.status = {"phase": "set", "label": self.name(e), "reps": done}
        if done > self._shown[1] and done >= 1:
            starts, end = (k[1], k[3]) if q >= J + K else (k[1][1], k[1][0])
            if starts is not None:
                ev.append({"event": "rep", "t": round(t, 2), "label": self.name(e), "n": done,
                           "ended": round(end - self.LAG_S, 2)})
                self._due.append((t + SPEED_WAIT_S, starts, end, e, done))
        self._shown = (self.name(e), done)
        return ev

    def _finish(self, h):
        _, e, starts, n, end = h
        edges = self._edges(starts, end)
        reps = self._numbers(edges, e)
        label, start, end = self.name(e), round(edges[0], 2), round(edges[-1], 2)
        tempo = [round(b - a, 2) for a, b in zip(edges[:-1], edges[1:])]
        prev = self.sets[-1] if self.sets else None
        if prev and prev["label"] == label and two_sided(self.keys[e]) and len(prev["bouts"]) == 1 \
                and start - prev["t_end"] <= SIDE_GAP_S:
            prev["bouts"].append(n)
            prev["rep_list"] += reps
            prev["tempo_s"] += tempo
            prev.update(t_end=end, event="set_update")
            return dict(prev)
        good = flag_implausible(reps)
        s = {"event": "set", "label": label, "reps": n, "bouts": [n],
             "t_start": start, "t_end": end, "tempo_s": tempo,
             "rest_s": round(start - prev["t_end"], 1) if prev else None,
             "mean_velocity": round(float(np.mean([r["mean_velocity"] for r in good])), 3) if good else None,
             "best_velocity": max((r["mean_velocity"] for r in good), default=None),
             "velocity_loss_pct": velocity_loss(good), "rom_m": round(float(np.median([r["rom_m"] for r in good])), 3)
             if good else None, "rep_list": reps}
        self.sets.append(s)
        return dict(s)

    def finish(self):
        """End of the workout: announce a set that is still waiting for its rest."""
        if not self.buf_t:
            return self.summary()
        t, ev = self.buf_t[-1], []
        if self.D.max() > self.Dbg:
            e, q = np.unravel_index(int(np.argmax(self.D)), self.D.shape)
            k = self.tok[e, q]
            if k is not None and q >= J:
                # in the finish states the last rep has ended; mid-rep, drop the unfinished one
                h = (k[0], e, k[1], k[2], k[3]) if q >= J + K else (k[0], e, k[1][1], k[2] - 1, k[1][0])
                self.hist = h
        h, fresh = self.hist, []
        while h is not None and h[4] is not None and h[4] > self.done_until:
            fresh.append(h)
            h = h[0]
        for h in reversed(fresh):
            if h[3] >= MIN_REPS:
                ev.append(self._finish(h))
            self.done_until = max(self.done_until, h[4])
        return self.summary(t)

    def summary(self, t=None):
        """The finished workout: every set in order, and each exercise's sets together."""
        by = {}
        for s in self.sets:
            by.setdefault(s["label"], []).append(s)
        rest = [s["rest_s"] for s in self.sets if s["rest_s"] is not None]
        return {"sets": self.sets, "n_sets": len(self.sets), "n_reps": sum(sum(s["bouts"]) for s in self.sets),
                "median_rest_s": float(np.median(rest)) if rest else None,
                "duration_s": round(t - self.sets[0]["t_start"], 1) if self.sets and t else None,
                "exercises": {lb: {"sets": len(x), "reps": [sum(s["bouts"]) for s in x],
                                   "best_velocity": [s["best_velocity"] for s in x]} for lb, x in by.items()}}


# ------------------------------------------------------------------ checked workouts
def _sessions(root):
    from .evaluate import trusted_sessions
    return trusted_sessions(root)


def session_examples(sid, root):
    """(examples, background rows, t, X, data, sets) of one checked workout."""
    from .pipeline import load_session, logged_sets
    d, _, log, data = load_session(sid, root)
    wins = json.loads((d / "sets.json").read_text())["sets"]
    t, X = features(data)
    rows, keep = [], np.ones(len(t), bool)
    for i, (s, w) in enumerate(zip(logged_sets(log), wins)):
        if w.get("t_start") is None or w.get("skipped"):
            continue
        keep &= ~((t > w["t_start"] - 1) & (t < w["t_end"] + 1))
        rows.append({"set": i + 1, "label": canonical_name(s["exercise"]), "key": exercise_key(s["exercise"]),
                     "reps": s["reps"], "kg": s.get("kg"), "t0": w["t_start"], "t1": w["t_end"],
                     "unsure": bool(w.get("unsure")), "reps_unsure": bool(w.get("reps_unsure"))})
    ex = []
    for r in rows:
        if r["unsure"]:
            continue
        auto = analyze_set(data, r["t0"], r["t1"], r["key"], fs=50.0, upright=False, speeds=False)["reps"]
        n = r["reps"] if not r["reps_unsure"] else max(3, sum(a["ok"] for a in auto))
        lo = max([x["t1"] for x in rows if x["t1"] <= r["t0"] + 1], default=-np.inf)
        hi = min([x["t0"] for x in rows if x["t0"] >= r["t1"] - 1], default=np.inf)
        ex.append(LiveModel.example(t, X, r["label"], r["key"], n, r["t0"], r["t1"],
                                    [(a["t_start"], a["t_end"]) for a in auto], lo, hi))
    return ex, X[keep][::3], t, X, data, rows


def model_from(parts):
    # one exercise, many names: group under the first name seen
    names, ex = [], []
    for p in parts:
        for e in p[0]:
            canon = next((c for c in names if same_exercise(c, e["label"])), None)
            if canon is None:
                names.append(e["label"])
            ex.append({**e, "label": canon or e["label"]})
    return LiveModel.fit(ex, np.vstack([p[1] for p in parts]))


def run(model, data, plan=None):
    """Stream a recording through a tracker. Returns (tracker, events)."""
    tr, ev = LiveTracker(model, plan), []
    gyro = data["gyro"] if "gyro" in data else np.zeros_like(data["acc"])
    for t, a, g, w in zip(data["t"], data["acc"], data["grav"], gyro):
        ev += tr.push(t, a, g, w)
    tr.finish()
    return tr, ev


def score(sets, rows):
    """Same rules as vbt.infer.shadow_test: found, named, counted, all with the log hidden."""
    pairs = sorted(((min(r["t1"], s["t_end"]) - max(r["t0"], s["t_start"]), i, j)
                    for i, r in enumerate(rows) for j, s in enumerate(sets)), reverse=True)
    m, used = {}, set()
    for ov, i, j in pairs:
        if ov > 0 and i not in m and j not in used:
            m[i] = j
            used.add(j)
    out = {"n_sets": 0, "n_reps_checked": 0, "found": 0, "named": 0, "reps_exact": 0, "reps_within1": 0,
           "fully_right": 0, "false_sets": len(sets) - len(m), "rows": []}
    for i, r in enumerate(rows):
        if r["unsure"]:
            continue
        s = sets[m[i]] if i in m else None
        named = bool(s) and same_exercise(s["label"], r["label"])
        units = (s["bouts"] if two_sided(r["key"]) else [sum(s["bouts"])]) if s else None
        err = max(abs(u - r["reps"]) for u in units) if s else None
        ok = not r["reps_unsure"]
        out["n_sets"] += 1
        out["n_reps_checked"] += ok
        out["found"] += bool(s)
        out["named"] += named
        if s and ok:
            out["reps_exact"] += err == 0
            out["reps_within1"] += err <= 1
            out["fully_right"] += named and err == 0
        out["rows"].append({**{k: r[k] for k in ("set", "label", "kg", "reps", "reps_unsure")},
                            "guess": s["label"] if s else None, "sensed": units, "named": named, "rep_err": err})
    out["readiness_pct"] = round(100 * out["fully_right"] / out["n_reps_checked"], 1) if out["n_reps_checked"] else None
    return out


KEYS = ("n_sets", "n_reps_checked", "found", "named", "reps_exact", "reps_within1", "fully_right", "false_sets")


def _eval_one(args):
    warnings.filterwarnings("ignore")
    sid, root, use_plan = args
    ids = _sessions(root)
    model = model_from([session_examples(s, root) for s in ids if s != sid])
    _, _, _, _, data, rows = session_examples(sid, root)
    plan = sorted({r["label"] for r in rows}) if use_plan else None
    tr, ev = run(model, data, plan)
    return {"session": sid, **score(tr.sets, rows)}


def evaluate(root, plan=False, jobs=2):
    """Every checked workout streamed through a model trained on the *other* workouts."""
    import multiprocessing as mp
    ids = _sessions(root)
    if len(ids) < 2:
        raise SystemExit("needs at least two checked workouts")
    with mp.get_context("fork").Pool(min(jobs, len(ids))) as pool:
        ses = pool.map(_eval_one, [(s, root, plan) for s in ids], chunksize=1)
    tot = {k: sum(s[k] for s in ses) for k in KEYS}
    tot["readiness_pct"] = round(100 * tot["fully_right"] / max(1, tot["n_reps_checked"]), 1)
    return {"plan_known": plan, "total": tot, "sessions": ses}


def main(argv=None):
    import os
    from .pipeline import SESSIONS, ROOT
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="python -m vbt.live", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="eval", choices=["eval", "replay", "export"])
    ap.add_argument("arg", nargs="?", help="session id (replay) or output file (export)")
    ap.add_argument("--plan", action="store_true", help="tell the tracker which exercises are planned (not the reps)")
    ap.add_argument("--rows", action="store_true", help="print every set")
    ap.add_argument("--record", action="store_true", help="write data/eval/live.json")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if a.cmd == "export":
        ids = _sessions(SESSIONS)
        m = model_from([session_examples(s, SESSIONS) for s in ids])
        out = Path(a.arg or ROOT / "apple/model.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**m.to_json(), "trained_on": ids}))
        print(f"{out}: {len(m.ex)} exercises from {len(ids)} workouts, {out.stat().st_size / 1024:.0f} KB")
        return
    if a.cmd == "replay":
        ids = [s for s in _sessions(SESSIONS) if s != a.arg]
        from .pipeline import load_session
        data = load_session(a.arg)[3]
        tr, ev = run(model_from([session_examples(s, SESSIONS) for s in ids]), data)
        for e in ev:
            if e["event"] == "rep":
                print(f"{e['t']:8.1f}  {e['label']:<34} rep {e['n']:>2}")
            elif e["event"] == "speed":
                print(f"{e['t']:8.1f}  {'':<34}        {e['mean_velocity']:.2f} m/s")
            else:
                print(f"{e['t_end']:8.1f}  == {e['label']}: {'+'.join(map(str, e['bouts']))} reps, "
                      f"rest before {e['rest_s'] or 0:.0f} s, speed loss {e['velocity_loss_pct']}%")
        return
    res = evaluate(SESSIONS, a.plan, a.jobs)
    for s in res["sessions"] + [{"session": "ALL       ", **res["total"]}]:
        print(f"{s['session']}  found {s['found']}/{s['n_sets']}  named {s['named']}  reps exact {s['reps_exact']}"
              f"/{s['n_reps_checked']}  within 1 {s['reps_within1']}  fully right {s['fully_right']}"
              f" ({s['readiness_pct']}%)  false sets {s['false_sets']}")
        for r in s.get("rows", []) if a.rows else []:
            mark = "  " if r["named"] and r["rep_err"] == 0 else "x "
            print(f"   {mark}{r['set']:>2} {r['label']:<34}{r['kg'] or 0:>6} logged {r['reps']:>2}  "
                  f"live {r['sensed']} {'' if r['named'] else r['guess'] or 'not found'}"
                  f"{' (count unsure)' if r['reps_unsure'] else ''}")
    if a.record:
        p = ROOT / ("data/eval/live_plan.json" if a.plan else "data/eval/live.json")
        p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
