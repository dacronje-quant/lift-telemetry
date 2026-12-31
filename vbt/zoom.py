"""Close-up review plots: any time spans of a session, with the set windows on top.

    python -m vbt.pipeline zoom <id> <png> 3720:3760 3826:3862 ...

One row per span (recording clock, s): wrist orientation (gravity x red, y green,
z blue), motion |a| (black, offset), rotation rate y (magenta, offset), floor contacts
(purple ticks: the sharp jolts deadlift reps end with) and the current windows from
sets.json (shaded, with log number and exercise). This is the view used to settle a
window's edges and count reps by eye, e.g. 2026-11-29: pushdowns ramp red slowly and
drop sharply each rep, curls flip red from -0.9 to +0.6, deadlift reps end in a jolt.
"""
import json
from pathlib import Path

import numpy as np

from .head_motion import has_head, head_tilt_series
from .workout import _session_jolt, FLOOR_K


def parse_span(text):
    a, b = (float(x) for x in text.split(":"))
    if b <= a:
        raise ValueError(f"span {text}: end must be after start")
    return a, b


def zoom_png(sid, path, spans, root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .pipeline import load_session, logged_sets, SESSIONS
    d, meta, log, data = load_session(sid, root or SESSIONS)
    t = data["t"]
    g = data["grav"] / np.linalg.norm(data["grav"], axis=1, keepdims=True)
    acc = np.linalg.norm(data["acc"], axis=1)
    gy = data["gyro"][:, 1] if data.get("gyro") is not None else np.zeros_like(t)
    jolt, med = _session_jolt(data)
    ht, htilt = (data["head"]["t"], head_tilt_series(data["head"]) / 90.0) if has_head(data) else (None, None)
    logged = logged_sets(log)
    wins = json.loads((d / "sets.json").read_text())["sets"]
    fig, axs = plt.subplots(len(spans), 1, figsize=(16, 2.7 * len(spans)), squeeze=False)
    for ax, (a, b) in zip(axs[:, 0], spans):
        m = (t >= a) & (t <= b)
        for i, c in enumerate("rgb"):
            ax.plot(t[m], g[m, i], c, lw=.8)
        if ht is not None:
            hm = (ht >= a) & (ht <= b)
            if np.any(hm):
                ax.plot(ht[hm], htilt[hm], "c--", lw=.9, alpha=.85)
        ax.plot(t[m], acc[m] / 9.81 - 1.2, "k", lw=.6)
        ax.plot(t[m], gy[m] / 8 - 2.2, "m", lw=.6)
        k = np.flatnonzero(m & (jolt > FLOOR_K * med))
        ax.plot(t[k], np.full(len(k), -2.8), "|", c="purple", ms=8)
        for h, w in zip(logged, wins):
            if w.get("t_start") is None or w["t_end"] < a or w["t_start"] > b:
                continue
            ax.axvspan(w["t_start"], w["t_end"], color="C0", alpha=.12)
            ax.text(max(w["t_start"], a), 1.08, f"{h['log_index']} {h['exercise'][:22]} {h['kg']:g}x{h['reps']}",
                    fontsize=8)
        step = 5 if b - a <= 120 else 10 if b - a <= 300 else 30
        ax.set_xticks(np.arange(np.ceil(a / step) * step, b + 1e-9, step))
        ax.set_xlim(a, b)
        ax.set_ylim(-3, 1.25)
        ax.grid(alpha=.3)
    axs[0, 0].set_title(f"{sid}: gravity x/y/z (r/g/b), |a| (black), rotation y (magenta), "
                        f"floor contacts (purple), windows (blue)", loc="left", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)
    return Path(path)
