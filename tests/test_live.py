"""Live mode (vbt.live) on made-up workouts: no real recordings needed."""
import numpy as np
import pytest

from vbt import live as L
from vbt.workout import G

FS = L.FS
LIFTS = {   # label: (wrist direction at rest, direction at the turnaround, height travel m, rep s)
    "Bench Press (Barbell)": ([0.95, -0.1, 0.1], [0.95, 0.1, -0.1], -0.40, 2.4),
    "Hammer Curl (Dumbbell)": ([-0.98, 0.1, 0.0], [0.5, 0.8, 0.0], 0.35, 2.8),
}


def _workout(plan, seed, tempo=1.0):
    """plan: [(label, reps)]. Rest with fidgeting, setup move, reps, re-rack. Returns (data, rows)."""
    rng = np.random.default_rng(seed)
    grav, h, rows, t = [], [], [], 0.0

    def go(g0, g1, h0, h1, sec):
        nonlocal t
        n = int(sec * FS)
        s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, endpoint=False))
        grav.extend(np.outer(1 - s, g0) + np.outer(s, g1))
        h.extend(h0 + s * (h1 - h0))
        t += n / FS

    g = np.array([0.0, 0.3, -0.95])
    for label, reps in plan:
        a, b, dz, per = LIFTS[label]
        a, b = np.array(a), np.array(b)
        for _ in range(8):                                # rest: small aimless arm moves
            q = g + rng.normal(0, 0.35, 3)
            go(g, q, 0, rng.normal(0, 0.03), rng.uniform(0.8, 2.5))
            g = q
            go(g, g, h[-1], 0, 0.6)
        go(g, a, 0, 0.12, 1.2)                            # unrack: must not count as a rep
        go(a, a, 0.12, 0, 1.0)
        t0 = t
        for _ in range(reps):
            p = per * tempo * rng.uniform(0.9, 1.1) / 2
            go(a, b, 0, dz, p)
            go(b, a, dz, 0, p)
        rows.append({"set": len(rows) + 1, "label": label, "key": L.exercise_key(label), "reps": reps, "kg": 10.0,
                     "t0": t0, "t1": t, "unsure": False, "reps_unsure": False, "per": per * tempo})
        g = np.array([0.1, 0.5, -0.8])
        go(a, g, 0, 0, 1.0)
    go(g, g, 0, 0, 8.0)
    grav = np.array(grav)
    grav /= np.linalg.norm(grav, axis=1, keepdims=True)
    h = np.convolve(np.r_[[h[0]] * 3, h, [h[-1]] * 3], np.ones(7) / 7, "valid")
    up = np.gradient(np.gradient(h, 1 / FS), 1 / FS)
    gyro = np.cross(grav, np.gradient(grav, 1 / FS, axis=0)) + rng.normal(0, 0.03, grav.shape)
    acc = up[:, None] * grav + rng.normal(0, 0.08, grav.shape)
    return {"t": np.arange(len(h)) / FS, "acc": acc, "grav": grav * G, "gyro": gyro}, rows


def _part(data, rows):
    t, X = L.features(data)
    keep = np.ones(len(t), bool)
    ex = []
    for r in rows:
        keep &= ~((t > r["t0"] - 1) & (t < r["t1"] + 1))
        ex.append(L.LiveModel.example(t, X, r["label"], r["key"], r["reps"], r["t0"], r["t1"]))
    return ex, X[keep]


B, C = LIFTS
PLAN = [(B, 5), (B, 8), (C, 10), (C, 6)]


@pytest.fixture(scope="module")
def model():
    return L.model_from([_part(*_workout(PLAN, s, tempo)) for s, tempo in ((1, 1.0), (2, 1.15))])


def test_streaming_features_have_no_memory_of_the_future():
    data, _ = _workout(PLAN[:1], 3)
    cut = {k: v[:400] for k, v in data.items()}
    np.testing.assert_allclose(L.features(data)[1][:200], L.features(cut)[1])


def test_names_and_counts_a_new_workout_live(model):
    data, rows = _workout([(C, 7), (B, 6), (C, 12), (B, 3)], 11, tempo=1.05)
    tr, ev = L.run(model, data)
    r = L.score(tr.sets, rows)
    assert (r["found"], r["named"], r["reps_exact"], r["false_sets"]) == (4, 4, 4, 0)
    # every rep was announced once, in order, and soon after it ended
    ticks = [e for e in ev if e["event"] == "rep"]
    assert [e["n"] for e in ticks] == [n for k in (7, 6, 12, 3) for n in range(1, k + 1)]
    assert np.median([e["t"] - e["ended"] for e in ticks]) < 0.6
    assert tr.sets[1]["rest_s"] > 5


def test_live_means_causal(model):
    """What was announced by time T can't depend on what came after T."""
    data, _ = _workout([(B, 6), (C, 8)], 12)
    full = L.run(model, data)[1]
    T = data["t"][int(len(data["t"]) * 0.6)]
    part = L.run(model, {k: v[data["t"] <= T] for k, v in data.items()})[1]
    when = lambda e: e["t"] if "t" in e else e["t_end"] + L.HOLD_S + 0.2  # noqa: E731
    assert [e for e in full if when(e) <= T][: len(part)] == part[: len([e for e in full if when(e) <= T])]
    assert len(part) > 8


def test_rep_speed_and_range(model):
    data, rows = _workout([(B, 8)], 13)
    reps = [r for r in L.run(model, data)[0].sets[0]["rep_list"] if r and r["ok"]]
    assert len(reps) >= 6
    assert np.median([r["rom_m"] for r in reps]) == pytest.approx(0.40, abs=0.08)
    assert np.median([r["mean_velocity"] for r in reps]) == pytest.approx(0.40 / (rows[0]["per"] / 2), rel=0.25)


def test_model_file_round_trip(model):
    import json
    again = L.LiveModel.from_json(json.loads(json.dumps(model.to_json())))
    data, rows = _workout(PLAN, 14)
    a, b = L.run(model, data)[0].sets, L.run(again, data)[0].sets
    assert [(s["label"], s["reps"], s["t_end"]) for s in a] == [(s["label"], s["reps"], s["t_end"]) for s in b]


def test_new_exercise_from_one_set(model):
    """Shown once with its rep count, a lift is known from the next set on."""
    lab = "Lateral Raise (Dumbbell)"
    LIFTS[lab] = ([-0.9, 0.2, 0.3], [0.1, 0.2, 0.95], 0.55, 2.2)
    try:
        ex, bg = _part(*_workout([(B, 5), (C, 8)], 1))
        m = L.LiveModel.fit(ex, bg)
        data, rows = _workout([(lab, 10), (lab, 8), (C, 6)], 15)
        assert L.score(L.run(m, data)[0].sets, rows)["named"] < 3
        m.add(_part(data, rows)[0][0])
        r = L.score(L.run(m, data)[0].sets, rows)
        assert (r["named"], r["reps_exact"]) == (3, 3)
    finally:
        del LIFTS[lab]


def test_plan_settles_names_and_unlocks_hand_still_lifts(model):
    data, _ = _workout([(C, 8)], 16)
    tr = L.run(model, data, plan=["Curl (EZ Bar)"])[0]              # same kind of lift, other name
    assert [s["label"] for s in tr.sets] == ["Curl (EZ Bar)"]
    still = L.LiveModel()
    still.bg, still.ex = model.bg, {"Lying Leg Curl (Machine)": {**model.ex[C], "key": "machine"}, B: model.ex[B]}
    assert L.LiveTracker(still).labels == [B]
    assert L.LiveTracker(still, plan=["Lying Leg Curl (Machine)"]).labels == ["Lying Leg Curl (Machine)"]


def test_finish_mid_set_drops_the_unfinished_rep(model):
    data, rows = _workout([(B, 6)], 17)
    T = rows[0]["t0"] + 4.5 * (rows[0]["t1"] - rows[0]["t0"]) / 6
    tr = L.run(model, {k: v[data["t"] <= T] for k, v in data.items()})[0]
    assert [s["reps"] for s in tr.sets] == [4]
    assert tr.summary()["n_reps"] == 4


def test_up_is_up_on_a_real_recording():
    """A squat starts by going DOWN. Synthetic data can't catch a wrong sign convention (it shares
    it); until 2026-12-27 every speed in the reports was the lowering phase."""
    from vbt.core import vertical_acceleration
    from vbt.pipeline import SESSIONS, load_session
    from vbt.workout import drift_free_velocity
    data = load_session("2026-11-14", SESSIONS)[3]
    for t0, t1 in ((193, 210), (306, 322.5), (522, 544), (717, 740.5), (1019.5, 1046.5)):   # 5 checked squat sets
        q = (data["t"] > t0 - 3) & (data["t"] < t1 + 3)
        v = drift_free_velocity(vertical_acceleration(data["acc"][q], data["grav"][q]), FS)
        assert v[np.flatnonzero(np.abs(v) > 0.45)[0]] < 0
