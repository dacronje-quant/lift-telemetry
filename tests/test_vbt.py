import json
import numpy as np
from vbt import synth_set, analyze, estimate_1rm


def test_rep_count_and_velocity():
    errs = []
    for seed in range(10):
        data, true_mv = synth_set(n_reps=6, seed=seed)
        res = analyze(data)
        assert res["rep_count"] == 6
        mv = np.array([r["mean_velocity"] for r in res["reps"]])
        errs.append(np.abs(mv - true_mv))
        assert res["velocity_loss_pct"] > 10
    errs = np.concatenate(errs)
    assert errs.mean() < 0.05 and errs.max() < 0.15


def test_e1rm():
    loads = [60, 80, 100, 120]
    v = [1.0 - 0.006 * l for l in loads]
    out = estimate_1rm(loads, v, mvt=0.3)
    assert abs(out["e1rm"] - 116.67) < 0.1


def test_session_split():
    from vbt import analyze_session
    parts, t0, counts = [], 0.0, [5, 3, 6]
    rng = np.random.default_rng(0)
    for i, n in enumerate(counts):
        d, _ = synth_set(n_reps=n, seed=i)
        rest = 60.0
        rt = np.arange(0, rest, 0.01)
        quiet = {"t": rt, "acc": rng.normal(0, 0.02 * 9.8, (len(rt), 3)),
                 "grav": np.tile(d["grav"][0], (len(rt), 1))}
        for seg in (d, quiet):
            parts.append({k: (seg[k] + t0 if k == "t" else seg[k]) for k in seg})
            t0 = parts[-1]["t"][-1] + 0.01
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "acc", "grav")}
    sets = analyze_session(data)
    assert [s["rep_count"] for s in sets] == counts


def _noisy_session(counts, rest_s=60.0, seed=0):
    """Sets separated by *non-quiet* rests (random wrist motion, like walking about)."""
    from vbt import synth_set
    rng = np.random.default_rng(seed)
    parts, t0, wins = [], 0.0, []
    for i, n in enumerate(counts):
        d, _ = synth_set(n_reps=n, seed=i)
        rt = np.arange(0, rest_s, 0.01)
        # aperiodic fidgeting: smoothed noise, ~1 m/s^2
        jitter = np.convolve(rng.normal(0, 3.0, len(rt)), np.ones(20) / 20, "same")
        rest = {"t": rt, "acc": np.c_[jitter, jitter * 0.5, -jitter] * 0.3,
                "grav": np.tile(d["grav"][0], (len(rt), 1))}
        for j, seg in enumerate((d, rest)):
            if j == 0:
                wins.append((t0, t0 + seg["t"][-1]))
            parts.append({k: (seg[k] + t0 if k == "t" else seg[k]) for k in seg})
            t0 = parts[-1]["t"][-1] + 0.01
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "acc", "grav")}
    return data, wins


def test_find_sets_ignores_fidgeting_rest():
    from vbt import find_sets
    data, wins = _noisy_session([6, 5, 8])
    found = find_sets(data, min_prom_m=0.1)
    assert len(found) == 3
    for f, (a, b) in zip(found, wins):
        assert a - 1 <= f["t_start"] and f["t_end"] <= b + 1


def test_analyze_set_counts_and_velocity():
    from vbt import synth_set, analyze_set
    for seed in range(5):
        data, true_mv = synth_set(n_reps=7, seed=seed)
        res = analyze_set(data, data["t"][0] + 0.5, data["t"][-1] - 0.5, "bench")
        assert res["rep_count"] == 7
        mv = np.array([r["mean_velocity"] for r in res["reps"]])
        assert np.abs(mv - true_mv).mean() < 0.08
        assert res["velocity_loss_pct"] > 10          # synth set slows down


def test_down_concentric_profile():
    """Pulldown-style: fast pull down from a rest at the top, slow return.

    Time-reversing the synthetic bench set gives exactly that (accel is
    invariant under t -> -t), with the reps in reverse order.
    """
    from vbt import synth_set, analyze_set
    data, true_mv = synth_set(n_reps=6, seed=3)
    flipped = {**data, "acc": data["acc"][::-1]}
    true_mv = true_mv[::-1]
    res = analyze_set(flipped, data["t"][0] + 0.5, data["t"][-1] - 0.5, "pulldown")
    assert res["rep_count"] == 6
    mv = np.array([r["mean_velocity"] for r in res["reps"]])
    assert np.abs(mv - true_mv).mean() < 0.1


def test_exercise_key_and_hevy_names():
    from vbt import exercise_key
    from vbt.hevy import parse_hevy_text
    from pathlib import Path
    sets = parse_hevy_text((Path(__file__).parents[1] / "data/sessions/2026-11-01/log_source.txt").read_text())
    keys = [exercise_key(s["exercise"]) for s in sets]
    assert None not in keys and len(sets) == 22
    assert keys.count("bench") == 4 and keys.count("lateral") == 2


def test_loso_classifier_separates_orientations():
    from vbt import loso_classify
    rng = np.random.default_rng(1)
    X = np.r_[rng.normal(0, .1, (6, 3)) + [1, 0, 0], rng.normal(0, .1, (6, 3)) + [0, 1, 0],
              rng.normal(0, .1, (6, 3)) + [0, 0, 1]]
    y = np.repeat(["a", "b", "c"], 6)
    for m in ("centroid", "knn"):
        pred, acc = loso_classify(X, y, method=m)
        assert acc == 1.0


def test_set_features_orientation():
    from vbt import synth_set, set_features
    data, _ = synth_set(n_reps=5, seed=2)
    f = set_features(data, data["t"][0], data["t"][-1])
    g = data["grav"][0] / np.linalg.norm(data["grav"][0])
    assert np.allclose([f["g_x"], f["g_y"], f["g_z"]], g, atol=1e-6)
    assert 30 < f["rom_cm"] < 70


# ---------------------------------------------------------------- pipeline pieces

def test_align_finds_sets_in_noisy_session():
    """Log-guided detection on synthetic sets separated by fidgeting rests."""
    from vbt.align import detect_sets, evaluate_alignment
    counts = [6, 5, 8, 6]
    data, wins = _noisy_session(counts, rest_s=70.0, seed=3)
    logged = [{"exercise": "Bench Press (Barbell)", "label": "Bench Press (Barbell)",
               "exercise_key": "bench", "reps": n, "kg": 60.0} for n in counts]
    found, _ = detect_sets(data, logged)
    truth = [{"t_start": a, "t_end": b} for a, b in wins]
    ev = evaluate_alignment(found, truth)
    assert ev["recall"] == 1.0
    assert all(f["n_sensed"] >= n - 1 for f, n in zip(found, counts))


def test_evaluate_alignment_scores():
    from vbt.align import evaluate_alignment
    truth = [{"t_start": 0, "t_end": 10}, {"t_start": 50, "t_end": 60}]
    good = [{"skipped": False, "t_start": 1, "t_end": 9}, {"skipped": False, "t_start": 50, "t_end": 62}]
    swapped = [{"skipped": False, "t_start": 50, "t_end": 60}, {"skipped": True, "t_start": None, "t_end": None}]
    assert evaluate_alignment(good, truth)["recall"] == 1.0
    assert evaluate_alignment(swapped, truth)["recall"] == 0.0


def test_count_verdict_interval():
    from vbt import count_verdict
    reps = [{"t_turn": float(i), "ok": i not in (0, 6)} for i in range(7)]  # 7 cycles, 5 clean
    assert count_verdict(reps, 7)[0] == "match"
    assert count_verdict(reps, 5)[0] == "ambiguous"
    assert count_verdict(reps, 9)[:2] == ("watch fewer", 2)
    assert count_verdict(reps, 3)[:2] == ("watch more", 2)
    legs = [{"t_turn": t, "ok": True} for t in (0, 2, 4, 6, 20, 22, 24, 26)]
    v, d, bouts, clean = count_verdict(legs, 4, n_bouts=2)
    assert v == "match" and bouts == [4, 4]


def test_exercise_keys_cover_common_lifts():
    from vbt import exercise_key
    assert exercise_key("Squat (Barbell)") == "squat"
    assert exercise_key("Romanian Deadlift (Dumbbell)") == "rdl"
    assert exercise_key("Overhead Press (Barbell)") == "ohp"
    assert exercise_key("Leg Press (Machine)") == "machine"
    assert exercise_key("Bicep Curl (Cable)") == "curl"
    assert exercise_key("Something New") == "auto"


def test_report_title_and_codes():
    from vbt.pipeline import report_title, short_code
    assert report_title("Sunday — Full Body C | Enhanced Comeback W1–2") == "Full Body C"
    assert report_title("Push Day") == "Push Day"
    taken = set()
    a = short_code("Bench Press (Barbell)", taken, "bench"); taken.add(a)
    b = short_code("Incline Bench Press (Dumbbell)", taken, "bench")
    assert a == "BP" and b != a


def test_ingest_roundtrip(tmp_path):
    """Zip with a Sensor Logger-style WristMotion.csv -> 25 Hz session folder."""
    import zipfile
    import pandas as pd
    from vbt import synth_set, load_watch_csv
    from vbt.ingest import ingest, COLS
    data, _ = synth_set(n_reps=5, seed=1)
    G = 9.80665
    t = data["t"] + 1.5
    df = pd.DataFrame({"time": (1.79e18 + t * 1e9).astype("int64"), "seconds_elapsed": t})
    for i, ax in enumerate("XYZ"):
        df[f"rotationRate{ax}"] = 0.0
        df[f"gravity{ax}"] = data["grav"][:, i] / G
        df[f"acceleration{ax}"] = data["acc"][:, i] / G
    z = tmp_path / "rec.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("WristMotion.csv", df.to_csv(index=False))
        f.writestr("Metadata.csv", "version,device name,recording epoch time,recording time,"
                   "recording timezone\n4,Watch,1793525926050,2026-11-01_09-38-46,Europe/Stockholm\n")
    hevy = "Test Day\nSunday, Nov 01, 2026 at 10:37am\n\nBench Press (Barbell)\nSet 1: 60 kg x 5\n"
    d = ingest(z, hevy, root=tmp_path / "sessions")
    assert d.name == "2026-11-01"
    small = load_watch_csv(d / "sensor_25hz.csv.gz", keep_clock=True)
    assert abs(small["t"][0] - 1.5) < 0.05
    assert abs(np.median(np.diff(small["t"])) - 0.04) < 1e-6
    meta = json.loads((d / "meta.json").read_text())
    assert meta["timezone"] == "Europe/Stockholm" and meta["log_minus_recording_s"] == -106
    assert set(COLS) <= set(pd.read_csv(d / "sensor_25hz.csv.gz").columns)


def test_pipeline_end_to_end(tmp_path):
    """Synthetic noisy session -> ingest -> run (auto windows) -> analysis.json."""
    import zipfile
    import pandas as pd
    from vbt.ingest import ingest
    from vbt.pipeline import run
    counts = [6, 5, 7]
    data, _ = _noisy_session(counts, rest_s=60.0, seed=5)
    G = 9.80665
    t = data["t"] + 2.0
    df = pd.DataFrame({"time": (1.79e18 + t * 1e9).astype("int64"), "seconds_elapsed": t})
    for i, ax in enumerate("XYZ"):
        df[f"rotationRate{ax}"] = 0.0
        df[f"gravity{ax}"] = data["grav"][:, i] / G
        df[f"acceleration{ax}"] = data["acc"][:, i] / G
    z = tmp_path / "rec.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("WristMotion.csv", df.to_csv(index=False))
    hevy = ("Push A\nMonday, Nov 02, 2026 at 6:05pm\n\nBench Press (Barbell)\n"
            + "".join(f"Set {i + 1}: 60 kg x {n}\n" for i, n in enumerate(counts)))
    root = tmp_path / "sessions"
    d = ingest(z, hevy, root=root)
    out = run(d.name, root=root, html=False, quiet=True)
    assert out["summary"]["n_seen"] == 3
    assert [s["sensor_reps"] >= n - 1 for s, n in zip(out["sets"], counts)] == [True] * 3
    assert json.loads((d / "sets.json").read_text())["source"] == "auto"
    assert (d / "analysis.json").exists()


# ---------------------------------------------------------------- any log, any sensor

def test_log_formats():
    from vbt.logs import parse_log
    s, i = parse_log("Push day\nNov 3, 2026 at 6:15pm\n\nBench press\n60kg x 5\n70 x 5 @8\n"
                     "3x5 @ 80kg\nPull-ups: 3 x 8\nLateral raise: 8kg x 12, 8kg x 10\n")
    assert i["source"] == "text" and i["start_local"] == "2026-11-03T18:15:00"
    assert [(x["exercise"], x["kg"], x["reps"]) for x in s[:5]] == [
        ("Bench press", 60, 5), ("Bench press", 70, 5), ("Bench press", 80, 5),
        ("Bench press", 80, 5), ("Bench press", 80, 5)]
    assert s[1]["rpe"] == 8 and sum(x["exercise"] == "Pull-ups" for x in s) == 3
    strong = ("Date,Workout Name,Exercise Name,Set Order,Weight,Reps,RPE\n"
              "2026-10-30 18:00:00,Legs,Squat (Barbell),1,100,5,7\n"
              "2026-11-02 07:30:00,Upper,Bench Press (Barbell),1,80,6,\n"
              "2026-11-02 07:30:00,Upper,Plank,1,0,0,\n")
    s, i = parse_log(strong)
    assert i["source"] == "strong" and len(s) == 1 and s[0]["kg"] == 80
    s, _ = parse_log("exercise;weight;unit;reps\nDeadlift;225;lb;5\n")
    assert abs(s[0]["kg"] - 102.06) < 0.01
    s, _ = parse_log("Leg day\nSquat: 225x5\n", default_unit="lb")
    assert abs(s[0]["kg"] - 102.06) < 0.01
    s, _ = parse_log('[{"exercise": "Row", "weight": 60, "reps": 10}]')
    assert s[0]["kg"] == 60 and s[0]["set"] == 1


def _raw_imu_frame(data, gyro_deg=True):
    """Synthetic set as an Android-style IMU CSV: specific force in m/s^2, gyro, ms clock."""
    import pandas as pd
    G = 9.80665
    raw = -(data["acc"] + data["grav"])            # canonical raw = gravity + user; flip sign
    return pd.DataFrame({"timestamp_ms": data["t"] * 1000 + 5000,
                         "acc_x": raw[:, 0], "acc_y": raw[:, 1], "acc_z": raw[:, 2],
                         "gyro_x": 0.0, "gyro_y": 0.0, "gyro_z": 0.0})


def test_generic_imu_csv_matches_device_motion(tmp_path):
    from vbt import synth_set, analyze_set
    from vbt.sensors import load_sensor
    data, true_mv = synth_set(n_reps=6, seed=4)
    p = tmp_path / "imu.csv"
    _raw_imu_frame(data).to_csv(p, index=False)
    for with_gyro in (True, False):
        df = __import__("pandas").read_csv(p)
        if not with_gyro:
            df = df[["timestamp_ms", "acc_x", "acc_y", "acc_z"]]
        df.to_csv(p, index=False)
        can, info = load_sensor(p)
        assert info["format"] == "imu-csv" and info["gravity"].startswith("estimated")
        G = 9.80665
        g = can[["gravityX", "gravityY", "gravityZ"]].to_numpy()
        g_true = data["grav"][0] / G
        assert np.degrees(np.arccos(np.clip(np.median(g @ g_true), -1, 1))) < 3
        d = {"t": can.seconds_elapsed.to_numpy(), "grav": g * G,
             "acc": can[["accelerationX", "accelerationY", "accelerationZ"]].to_numpy() * G}
        res = analyze_set(d, d["t"][0] + 0.5, d["t"][-1] - 0.5, "bench")
        assert res["rep_count"] == 6
        mv = np.array([r["mean_velocity"] for r in res["reps"]])
        # accelerometer-only is a documented compromise: velocity is less accurate
        assert np.abs(mv - true_mv).mean() < (0.08 if with_gyro else 0.15)


def test_bar_placement_counts_curls_from_height():
    from vbt.workout import profile_for
    assert profile_for("curl", "wrist")["channel"] == "gx"
    assert profile_for("curl", "bar")["channel"] == "pos"


def test_pipeline_generic_inputs(tmp_path):
    """Generic IMU CSV + typed notes -> report data, no Apple or Hevy involved."""
    from vbt.ingest import ingest
    from vbt.pipeline import run
    counts = [6, 5, 7]
    data, _ = _noisy_session(counts, rest_s=60.0, seed=7)
    p = tmp_path / "imu.csv"
    _raw_imu_frame(data).to_csv(p, index=False)
    notes = "Upper A\nNov 4, 2026 at 7:00am\n\nBench press\n" + "".join(f"60kg x {n}\n" for n in counts)
    d = ingest(p, notes, root=tmp_path / "sessions")
    assert json.loads((d / "log.json").read_text())["source"] == "text"
    out = run(d.name, root=tmp_path / "sessions", html=False, quiet=True)
    assert out["summary"]["n_seen"] == 3
    assert out["meta"]["log_source"] == "workout notes"
    assert all(abs(s["sensor_reps"] - n) <= 1 for s, n in zip(out["sets"], counts))


# ---------------------------------------------------------------- learning your lifting

def _fake_evidence(root, sid, n_sets, generic_err, alt_err, label="Bench Press (Barbell)", key="bench"):
    d = root / sid
    d.mkdir(parents=True)
    (d / "sets.json").write_text(json.dumps({"source": "reviewed", "sets": []}))
    from vbt.workout import FEATURES
    rows = [{"index": i + 1, "label": label, "key": key, "reps": 6, "bouts": 1, "generic": "pos/top",
             "trials": {"pos/top": {"err": generic_err, "n": 6 + generic_err},
                        "gy/top": {"err": alt_err, "n": 6 + alt_err}},
             "features": [0.1 * i] * len(FEATURES), "n_all": 7, "n_clean": 6,
             "rep_s": 2.5, "rom_m": 0.4, "rotation_deg": 10} for i in range(n_sets)]
    (d / "evidence.json").write_text(json.dumps({"session": sid, "sets_mtime": 0, "sets": rows}))


def test_personal_profile_needs_two_workouts(tmp_path):
    from vbt.personal import profiles
    curl = dict(label="Hammer Curl (Dumbbell)", key="curl")
    _fake_evidence(tmp_path, "2026-11-01", 4, generic_err=1, alt_err=0, **curl)
    p = profiles(tmp_path)["Hammer Curl (Dumbbell)"]
    assert p["best_signal"] == "gy/top" and not p["learned"]          # one workout is not enough
    _fake_evidence(tmp_path, "2026-11-08", 4, generic_err=1, alt_err=0, **curl)
    p = profiles(tmp_path)["Hammer Curl (Dumbbell)"]
    assert p["learned"] and p["profile"]["channel"] == "gy" and p["count_mode"] == "clean"
    # honest tests never use a session's own evidence
    assert profiles(tmp_path, exclude="2026-11-08")["Hammer Curl (Dumbbell)"]["n_sessions"] == 1


def test_personal_profile_never_replaces_a_better_evidenced_count(tmp_path):
    """Racked and floor lifts are counted without the re-rack / from floor contacts."""
    from vbt.personal import profiles
    for sid in ("2026-11-01", "2026-11-08"):
        _fake_evidence(tmp_path, sid, 4, generic_err=1, alt_err=0)
    assert not profiles(tmp_path)["Bench Press (Barbell)"]["learned"]


def test_personal_profile_not_adopted_when_generic_is_as_good(tmp_path):
    from vbt.personal import profiles
    for sid in ("2026-11-01", "2026-11-08"):
        _fake_evidence(tmp_path, sid, 3, generic_err=0, alt_err=0)
    assert not profiles(tmp_path)["Bench Press (Barbell)"]["learned"]


def test_sensor_only_finds_and_names_sets():
    """Two synthetic 'exercises' (different wrist tilts); prototypes from labelled sets."""
    from vbt import synth_set, set_features
    from vbt.personal import Prototypes
    from vbt.infer import infer_sets, _match
    from vbt.workout import FEATURES
    rng = np.random.default_rng(0)
    plan = [("A", 0, 6), ("A", 0, 5), ("B", 1, 8), ("B", 1, 7)]
    parts, t0, wins = [], 0.0, []
    for lab, seed, n in plan:
        d, _ = synth_set(n_reps=n, seed=seed)                 # same seed -> same wrist tilt
        rt = np.arange(0, 60.0, 0.01)
        jit = np.convolve(rng.normal(0, 3.0, len(rt)), np.ones(20) / 20, "same")
        rest = {"t": rt, "acc": np.c_[jit, jit * 0.5, -jit] * 0.3, "grav": np.tile(d["grav"][0], (len(rt), 1))}
        wins.append((lab, n, t0, t0 + d["t"][-1]))
        for seg in (d, rest):
            parts.append({k: (seg[k] + t0 if k == "t" else seg[k]) for k in seg})
            t0 = parts[-1]["t"][-1] + 0.01
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "acc", "grav")}
    rows = []
    for i, (lab, n, a, b) in enumerate(wins):
        f = set_features(data, a + 0.5, b - 0.5)
        rows.append({"index": i + 1, "label": lab, "key": "bench", "features": [f[k] for k in FEATURES]})
    protos = Prototypes(rows)
    inferred = infer_sets(data, protos)
    truth = [{"t_start": a, "t_end": b} for _, _, a, b in wins]
    m = _match(inferred, truth)
    assert len(m) == 4 and len(inferred) == 4
    for i, j in m.items():
        assert inferred[j]["guess"] == wins[i][0]
        assert abs(inferred[j]["reps"] - wins[i][1]) <= 1


def test_learning_page_is_separate(tmp_path):
    """Workout reports carry no learning sections; the learning page builds from sessions."""
    from pathlib import Path
    from vbt.learning import build, collect
    tpl = (Path(__file__).parents[1] / "vbt/templates/report.html").read_text()
    assert "sec-shadow" not in tpl and "personalTable" not in tpl
    root = tmp_path / "sessions"
    d = root / "2026-11-01"
    d.mkdir(parents=True)
    (d / "analysis.json").write_text(json.dumps({"date": "2026-11-01", "windows_source": "reviewed",
                                                 "summary": {"n_sets": 2}, "sets": []}))
    (d / "shadow.json").write_text(json.dumps({"mode": "other workouts", "n_sets": 2, "found": 2,
                                               "named": 1, "reps_exact": 1, "reps_within1": 2,
                                               "false_sets": 0, "fully_right": 1, "readiness_pct": 50.0,
                                               "rows": []}))
    c = collect(root, eval_dir=tmp_path)
    assert c["sessions"][0]["shadow"]["readiness_pct"] == 50.0
    out = build(root, tmp_path / "learning.html")
    html = out.read_text()
    assert "/*DATA*/" not in html and "readyChart" in html


def test_rep_shape_separates_movements():
    """Same rhythm, different wrist rotation -> different rep shapes; same movement -> similar."""
    from vbt import synth_set, analyze_set
    from vbt.workout import rep_shape
    a, _ = synth_set(n_reps=6, seed=2)
    b, _ = synth_set(n_reps=6, seed=2, noise=0.02)
    ra = analyze_set(a, a["t"][0] + 0.5, a["t"][-1] - 0.5, "bench")["reps"]
    rb = analyze_set(b, b["t"][0] + 0.5, b["t"][-1] - 0.5, "bench")["reps"]
    sa, sb = np.array(rep_shape(a, ra)), np.array(rep_shape(b, rb))
    assert sa.shape == (7 * 12,)
    # a rotating forearm: tilt gravity back and forth with each rep
    c = {k: v.copy() for k, v in a.items()}
    ang = 0.6 * np.sin(2 * np.pi * c["t"] / 2.6)
    g = c["grav"][0] / np.linalg.norm(c["grav"][0])
    perp = np.cross(g, [1.0, 0, 0]); perp /= np.linalg.norm(perp)
    c["grav"] = 9.80665 * (np.cos(ang)[:, None] * g + np.sin(ang)[:, None] * perp)
    sc = np.array(rep_shape(c, ra))
    assert np.abs(sa - sb).mean() < np.abs(sa - sc).mean()


def _set_with_roms(roms, fs=100.0, seed=0):
    """Wrist moving down/up per rep with the given ranges of motion (m), constant tilt."""
    rng = np.random.default_rng(seed)
    pos = [np.zeros(int(fs))]
    for rom in roms:
        te = np.linspace(0, 1, int(1.2 * fs))
        pos.append(-rom * (1 - np.cos(np.pi * te)) / 2)
        pos.append(np.full(int(0.15 * fs), -rom))
        tc = np.linspace(0, 1, int(0.9 * fs))
        pos.append(-rom + rom * (1 - np.cos(np.pi * tc)) / 2)
        pos.append(np.zeros(int(0.6 * fs)))
    pos.append(np.zeros(int(fs)))
    p = np.concatenate(pos)
    t = np.arange(len(p)) / fs
    a = np.gradient(np.gradient(p, t), t)
    g = np.array([0.2, -0.3, -0.93]); g /= np.linalg.norm(g)
    G = 9.80665
    acc = (-a)[:, None] * g[None, :] + rng.normal(0, 0.03 * G, (len(t), 3))
    return {"t": t, "acc": acc, "grav": np.tile(g * G, (len(t), 1))}


def test_first_rep_out_of_the_unrack_is_kept():
    """A shallow first rep breaks the chain's similar-size rule; the end extension keeps it."""
    from vbt import analyze_set
    data = _set_with_roms([0.15, 0.45, 0.45, 0.45, 0.45, 0.45])
    w = (data["t"][0] + 0.5, data["t"][-1] - 0.5)
    assert analyze_set(data, *w, "bench", extend=0)["rep_count"] == 5      # the old -1
    assert analyze_set(data, *w, "bench")["rep_count"] == 6


def test_exercise_key_whole_words():
    from vbt import exercise_key
    assert exercise_key("Dumbbell Row (knee on bench) (left arm)") == "row"
    assert exercise_key("Triceps Kickback (knee on bench)") == "extension"
    assert exercise_key("Narrow Grip Bench Press") == "bench"
    assert exercise_key("Squat Rack Shoulder Press") == "ohp"
    assert exercise_key("Pull-ups") == "bodyweight"


def test_reps_at_weight_log_with_numbered_exercises():
    from vbt.logs import parse_log, detect_format
    text = ("FULL BODY A — Sat 7 Nov 2026 — 1h 06m, 468 kcal, 3 sets / 22 reps\n\n"
            "1. Bench Press\n8 @ 40 kg (warm-up)\n8 @ 60 kg, rest 2:40\n\n"
            "2. Hammer Curl\n6 @ 21 kg\n")
    assert detect_format(text) == "text"            # commas + "reps" in the title is not a CSV header
    sets, info = parse_log(text)
    assert [(s["exercise"], s["reps"], s["kg"], s["warmup"]) for s in sets] == [
        ("Bench Press", 8, 40.0, True), ("Bench Press", 8, 60.0, False), ("Hammer Curl", 6, 21.0, False)]
    assert info["start_local"].startswith("2026-11-07")
    assert detect_format("Exercise,Weight,Reps\nBench,60,5\n") == "csv"


def test_recording_gaps_are_not_bridged_with_motion():
    import pandas as pd
    from vbt.ingest import downsample, find_gaps
    fs = 100.0
    t = np.r_[np.arange(0, 20, 1 / fs), np.arange(80, 100, 1 / fs)]       # watch paused 20 -> 80 s
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"seconds_elapsed": t,
                       "accelerationX": 0.3 * np.sin(2 * np.pi * 0.4 * t) + 0.01 * rng.standard_normal(len(t)),
                       "accelerationY": 0.0, "accelerationZ": 0.0,
                       "rotationRateX": 0.5, "rotationRateY": 0.0, "rotationRateZ": 0.0,
                       "gravityX": 0.0, "gravityY": 0.0, "gravityZ": -1.0})
    assert len(find_gaps(t)) == 1
    small, _ = downsample(df)
    inside = (small.seconds_elapsed > 21) & (small.seconds_elapsed < 79)
    assert (small.loc[inside, "valid"] == 0).all() and (small.loc[~inside & (small.seconds_elapsed < 19), "valid"] == 1).all()
    assert np.abs(small.loc[inside, ["accelerationX", "rotationRateX"]].to_numpy()).max() == 0.0
    full, _ = downsample(df[df.seconds_elapsed < 20])
    assert "valid" not in full.columns                                    # gap-free: unchanged format


def test_superset_sets_are_interleaved_in_the_order_done():
    from vbt.pipeline import logged_sets
    mk = lambda e, r: {"exercise": e, "reps": r, "kg": 20.0, "rpe": None, "warmup": False}   # noqa: E731
    log = {"sets": [mk("Squat", 5), mk("Pushdown", 14), mk("Pushdown", 9), mk("Hammer Curl", 12),
                    mk("Hammer Curl", 12), mk("Plank", 1)],
           "supersets": [["Pushdown", "Hammer Curl"]]}
    s = logged_sets(log)
    assert [(x["exercise"], x["log_index"]) for x in s] == [
        ("Squat", 1), ("Pushdown", 2), ("Hammer Curl", 4), ("Pushdown", 3), ("Hammer Curl", 5), ("Plank", 6)]


def test_partial_review_scores_only_checked_sets():
    from vbt.align import evaluate_alignment
    truth = [{"t_start": 0, "t_end": 10}, {"t_start": 20, "t_end": 30, "unsure": True},
             {"skipped": True, "t_start": None, "t_end": None}]
    found = [{"t_start": 1, "t_end": 10, "skipped": False}, {"t_start": 50, "t_end": 60, "skipped": False},
             {"skipped": True}]
    ev = evaluate_alignment(found, truth)
    assert ev["n_scored"] == 1 and ev["recall"] == 1.0 and ev["not_recorded_ok"] == "1/1"


def test_same_exercise_across_app_names():
    from vbt.infer import same_exercise
    assert same_exercise("Triceps Rope Pushdown", "Rope Cable Triceps Pushdown")
    assert same_exercise("Bench Press (Barbell)", "Bench Press")
    assert not same_exercise("Hammer Curl", "Triceps Rope Pushdown")
    assert not same_exercise("Leg Extension (Machine)", "Seated Leg Curl (Machine)")


def test_confirmed_aliases_join_differently_named_exercises():
    from vbt.workout import same_exercise, canonical_name
    assert same_exercise("Lat Pulldown", "Pulldown (Wide Parellel Grip)")          # user-confirmed
    assert canonical_name("lat pulldown") == "Pulldown (Wide Parellel Grip)"
    assert not same_exercise("Lat Pulldown", "Hammer Curl")


def test_excluded_session_is_not_learned_from(tmp_path):
    import json as _j
    from vbt.io import is_excluded
    d = tmp_path / "s"
    d.mkdir()
    assert not is_excluded(d)
    (d / "meta.json").write_text(_j.dumps({"exclude_from_learning": True}))
    assert is_excluded(d)


def test_evidence_staleness_follows_content_and_code(tmp_path, monkeypatch):
    import os
    from vbt import personal
    d = tmp_path / "2026-11-02"
    d.mkdir()
    (d / "sets.json").write_text(json.dumps({"source": "reviewed", "sets": []}))
    assert personal.evidence_is_stale(d)                          # no evidence yet
    (d / "evidence.json").write_text(json.dumps(
        {"sets_hash": personal._sets_hash(d), "code_hash": personal.code_hash(), "sets": []}))
    assert not personal.evidence_is_stale(d)
    os.utime(d / "sets.json", (1, 1))                             # a fresh clone: new mtime, same content
    assert not personal.evidence_is_stale(d)
    (d / "sets.json").write_text(json.dumps({"source": "reviewed", "sets": [{"t_start": 1}]}))
    assert personal.evidence_is_stale(d)                          # windows changed
    (d / "evidence.json").write_text(json.dumps(
        {"sets_hash": personal._sets_hash(d), "code_hash": personal.code_hash(), "sets": []}))
    monkeypatch.setattr(personal, "code_hash", lambda: "other-code")
    assert personal.evidence_is_stale(d)                          # algorithm changed


def test_reps_unsure_sets_never_teach_rep_counting(tmp_path):
    from vbt.personal import profiles
    # two workouts, but on the second the user wasn't sure of the counts (reps_unsure):
    # their trials are empty and reps None, so the alternative signal has 1 workout only
    _fake_evidence(tmp_path, "2026-11-01", 4, generic_err=1, alt_err=0)
    d = tmp_path / "2026-11-02"
    d.mkdir(parents=True)
    (d / "sets.json").write_text(json.dumps({"source": "reviewed", "sets": []}))
    from vbt.workout import FEATURES
    rows = [{"index": i + 1, "label": "Bench Press (Barbell)", "key": "bench", "reps": None,
             "reps_unsure": True, "bouts": 1, "generic": "pos/top", "trials": {},
             "features": [0.1 * i] * len(FEATURES), "n_all": 9, "n_clean": 2,
             "rep_s": 2.5, "rom_m": 0.4, "rotation_deg": 10} for i in range(3)]
    (d / "evidence.json").write_text(json.dumps({"session": "2026-11-02", "sets": rows}))
    p = profiles(tmp_path)["Bench Press (Barbell)"]
    assert p["n_sets"] == 7 and p["n_count_sets"] == 4     # prototype uses all, counting only 4
    assert p["n_sessions"] == 2 and not p["learned"]        # counts trusted on 1 workout only
    assert p["count_err_all"] == 1.0                        # unsure sets left out of count mode


def test_first_look_is_written_once(tmp_path):
    from vbt.evaluate import update_first_look
    so = {"mode": "other workouts", "n_sets": 10, "n_reps_checked": 8, "found": 9, "named": 7,
          "reps_exact": 4, "fully_right": 3, "readiness_pct": 37.5}
    sb = {"commit": "aaa", "when": "t1", "sessions": [{"session": "2026-11-30", "sensor_only": so}]}
    p = tmp_path / "first_look.json"
    assert update_first_look(sb, p)["2026-11-30"]["readiness_pct"] == 37.5
    sb2 = {"commit": "bbb", "when": "t2",
           "sessions": [{"session": "2026-11-30", "sensor_only": {**so, "readiness_pct": 80.0}}]}
    fl = update_first_look(sb2, p)                       # later, after fixes: not overwritten
    assert fl["2026-11-30"]["readiness_pct"] == 37.5 and fl["2026-11-30"]["commit"] == "aaa"


def test_sensorlogger_temp_copies_used_when_final_missing(tmp_path):
    """A Sensor Logger export zipped mid-save holds Metadata.csv.<tmp> instead of Metadata.csv."""
    import zipfile
    from vbt import sensors
    z = tmp_path / "rec.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Metadata.csv.aP2j", "device name,recording timezone\nWatch,Europe/Stockholm\n")
        f.writestr("HeartRate.csv", "time,bpm\n1,60\n")
        f.writestr("HeartRate.csv.MuRl", "time,bpm\n1,99\n")
    m = sensors._members(z)
    assert "Metadata.csv" in m and sensors.read_sensorlogger_meta(m)["timezone"] == "Europe/Stockholm"
    assert m["HeartRate.csv"]().decode().endswith("60\n")      # final file wins over temp copy


def test_first_look_skips_sessions_scored_before(tmp_path):
    from vbt.evaluate import update_first_look
    so = {"n_sets": 5, "readiness_pct": 40.0}
    sb = {"commit": "x", "when": "t", "sessions": [{"session": "old", "sensor_only": so},
                                                   {"session": "new", "sensor_only": so}]}
    fl = update_first_look(sb, tmp_path / "fl.json", scored_before={"old"})
    assert set(fl) == {"new"}


def test_floor_contacts_count_deadlift_touchdowns():
    """Sharp landings 4 s apart count once each; a weaker jolt 1.5 s after one (the bar
    settling) and a last touch-down just after the window still count right."""
    import numpy as np
    from vbt.workout import floor_contacts, count_verdict
    fs = 25.0
    t = np.arange(0, 60, 1 / fs)
    rng = np.random.default_rng(0)
    acc = rng.normal(0, 0.05, (len(t), 3))
    grav = np.tile([0, 0, 9.81], (len(t), 1))
    for tc, a in [(14, 30), (18, 30), (22, 30), (23.5, 12), (26, 30)]:
        acc[int(tc * fs), 2] += a
    data = {"t": t, "acc": acc, "grav": grav}
    c = floor_contacts(data, 10, 25)            # window ends before the last touch-down
    assert len(c) == 4 and abs(c[-1] - 26) < 0.1
    assert count_verdict([], 4, 1, floor_reps=4)[0] == "match"
    assert count_verdict([], 5, 1, floor_reps=4)[0] == "watch fewer"     # no cycles: falls back


def test_hevy_api_json_gives_sets_supersets_and_times():
    import json
    from vbt.logs import parse_log
    w = {"id": "x", "title": "Full Body A", "start_time": "2026-11-29T08:17:18+00:00",
         "end_time": "2026-11-29T09:25:20+00:00", "exercises": [
             {"index": 0, "title": "Bench Press (Barbell)", "superset_id": None, "sets": [
                 {"index": 0, "type": "warmup", "weight_kg": 40, "reps": 8, "rpe": None},
                 {"index": 1, "type": "normal", "weight_kg": 80, "reps": 6, "rpe": 7}]},
             {"index": 1, "title": "Triceps Pushdown", "superset_id": 0, "sets": [
                 {"index": 0, "type": "normal", "weight_kg": 21, "reps": 12, "rpe": None}]},
             {"index": 2, "title": "Hammer Curl (Dumbbell)", "superset_id": 0, "sets": [
                 {"index": 0, "type": "normal", "weight_kg": 12.5, "reps": 10, "rpe": None},
                 {"index": 1, "type": "normal", "weight_kg": None, "reps": None, "rpe": None}]}]}
    sets, info = parse_log(json.dumps({"page": 1, "workouts": [w]}))
    assert [(s["exercise"], s["kg"], s["reps"], s["warmup"]) for s in sets] == [
        ("Bench Press (Barbell)", 40.0, 8, True), ("Bench Press (Barbell)", 80.0, 6, False),
        ("Triceps Pushdown", 21.0, 12, False), ("Hammer Curl (Dumbbell)", 12.5, 10, False)]
    assert info["source"] == "hevy-api" and info["supersets"] == [["Triceps Pushdown", "Hammer Curl (Dumbbell)"]]
    assert info["start_utc"].startswith("2026-11-29T08:17:18")


def test_floor_verdict_never_contradicts_count():
    from vbt.workout import count_verdict
    reps = [{"t_turn": float(i), "ok": i < 6} for i in range(7)]    # 7 cycles, 6 clean
    assert count_verdict(reps, 5, 1, floor_reps=4)[0] == "ambiguous"  # 5 within [4, 7]
    assert count_verdict(reps, 9, 1, floor_reps=4)[:2] == ("watch fewer", 2)


# ------------------------------------------------------------------ fingerprints
def _motion(kind, n_reps, rep_s, rng, lead_s=4.0, start=0.0):
    """7-channel stand-in for vbt.fingerprint.channels: idle, n reps of one movement, idle."""
    fs = 25.0
    m, k = int(lead_s * fs), int(round(rep_s * fs))
    ph = 2 * np.pi * (np.arange(n_reps * k) / k + start)
    a, b = {"press": (0, 6), "curl": (1, 3), "row": (2, 5)}[kind]
    x = np.zeros((2 * m + len(ph), 7))
    x[m:m + len(ph), a] = 0.5 * np.cos(ph)
    x[m:m + len(ph), b] = np.sin(ph) + 0.3 * np.sin(2 * ph)
    x += rng.normal(0, 0.02, x.shape)
    return np.arange(len(x)) / fs, x, (m / fs, (m + len(ph)) / fs)


def _print_library(rng):
    from vbt.fingerprint import Library, window_print
    rows = []
    for day, tempo in (("d1", 2.0), ("d2", 2.6)):
        for kind, name in (("press", "Bench Press (Barbell)"), ("curl", "Hammer Curl (Dumbbell)"), ("row", "Seated Row")):
            for i in range(3):
                t, x, w = _motion(kind, 6, tempo + 0.1 * i, rng)
                p = window_print((t, x), *w)
                rows.append((day, i + 1, name, p["shape"], p["period_s"]))
    return Library(rows)


def test_fingerprint_matches_whatever_the_tempo_or_starting_point():
    from vbt.fingerprint import match, window_print
    rng = np.random.default_rng(1)
    lib = _print_library(rng)
    for kind, name in (("press", "Bench Press (Barbell)"), ("curl", "Hammer Curl (Dumbbell)"), ("row", "Seated Row")):
        for tempo, start in ((1.6, 0.0), (3.5, 0.4)):
            t, x, w = _motion(kind, 5, tempo, rng, start=start)
            r = match(lib, (t, x), *w)
            assert (r["exercise"], r["verdict"]) == (name, "match")
            assert abs(window_print((t, x), *w)["period_s"] - tempo) < 0.15
    # a movement that isn't stored is reported as unknown, not forced onto the nearest one
    t, x, w = _motion("press", 5, 2.0, rng)
    r = match(lib, (t, -x[:, [4, 5, 0, 1, 6, 2, 3]]), *w)
    assert r["exercise"] is None and r["verdict"] == "unknown"


def test_fingerprint_storage_is_small_and_lossless_enough():
    from vbt.fingerprint import decode, encode
    shape = np.random.default_rng(0).uniform(-1, 1, (16, 7))
    text = encode(shape)
    assert len(text) <= 152 and np.abs(decode(text) - shape).max() < 0.02


def test_fingerprint_edge_count_drops_rerack_only_on_racked_lifts():
    from vbt.fingerprint import edge_count
    rng = np.random.default_rng(2)
    lib = _print_library(rng)
    t, x, (a, b) = _motion("press", 5, 2.0, rng)
    reps = [{"t_start": a + 2 * i, "t_end": a + 2 * i + 2, "ok": True} for i in range(5)]
    assert edge_count(lib, (t, x), reps, "Bench Press (Barbell)", "bench") == 5
    rack = {"t_start": b, "t_end": b + 2, "ok": True}               # idle motion after the last rep
    assert edge_count(lib, (t, x), reps + [rack], "Bench Press (Barbell)", "bench") == 5
    assert edge_count(lib, (t, x), reps + [rack], "Bench Press (Barbell)", "curl") is None
    assert edge_count(lib, (t, x), reps + [rack], "Overhead Press", "ohp") is None   # never seen
    assert edge_count(None, (t, x), reps, "Bench Press (Barbell)", "bench") is None


def test_fingerprint_matching_runs():
    from vbt.fingerprint import matching_runs
    assert matching_runs([9, 1, 1, 9, 1, 1, 9, 9, 1, 1, 1], 2) == [(1, 6), (8, 11)]
    assert matching_runs([9, 9], 2) == [] and matching_runs([], 2) == []


def test_fingerprint_library_leaves_the_judged_workout_out(tmp_path):
    from vbt import fingerprint as F
    p = tmp_path / "fingerprints.json"
    one = {"set": 1, "kg": 1, "reps": 5, "period_s": 2.0, "shape": F.encode(np.ones((16, 7)) * 0.1)}
    p.write_text(json.dumps({"sessions": {
        d: {"source": "x", "prints": [{**one, "exercise": e} for e in ("Squat (Barbell)", "Hammer Curl")]}
        for d in ("d1", "d2")}}))
    assert set(F.load(tmp_path, path=p).session) == {"d1", "d2"}
    assert set(F.load(tmp_path, exclude="d1", path=p).session) == {"d2"}


def test_known_count_prefers_floor_contacts_then_edges():
    from vbt.workout import counted_reps, known_count
    reps = [{}] * 6
    assert known_count({"reps": reps, "floor_reps": 5, "edge_reps": 4}) == 5
    assert counted_reps({"reps": reps, "edge_reps": 5}) == 5
    assert counted_reps({"reps": reps, "edge_reps": None}) == 6
    assert counted_reps({"reps": reps, "edge_reps": 5}, n_bouts=2) == 6


def test_learned_signal_is_judged_on_the_count_shown():
    """Doubtful cycles are not free, and a workout never vouches for itself."""
    from vbt.personal import _count_error, _held_out
    reps = [{"t_start": i, "t_end": i + 1, "ok": i < 5} for i in range(9)]
    assert _count_error(reps, 9, 1) == 0 and _count_error(reps, 5, 1) == 4 and _count_error([], 5, 1) == 5
    # signal "b" is perfect on day 1 only: day 1 must not pick it for its own sets
    row = lambda day, a, b: {"session": day, "trials": {"a": {"err": a}, "b": {"err": b}}}  # noqa: E731
    rows = [row("d1", 1, 0), row("d1", 1, 0), row("d1", 1, 0), row("d2", 0, 1)]
    assert _held_out(rows, "a") == (0.75, 1.0)       # learn-then-apply is worse than generic


# ------------------------------------------------------------------ exercise page
def test_exercise_page_calls_a_change_only_beyond_set_to_set_noise():
    from vbt.exercises import noise, set_speed, trends
    assert set_speed([0.18, 0.25, 0.26, 0.24, 0.20]) == 0.25          # slow first rep left out
    assert set_speed([0.17, 0.25, 0.27]) == 0.26                       # also in a set of three
    assert set_speed([0.3]) is None and set_speed([]) is None and set_speed(None) is None
    row = lambda date, kg, v: {"date": date, "kg": kg, "speed": v}  # noqa: E731
    sets = [row("d1", 80, 0.50), row("d1", 80, 0.52), row("d1", 80, 0.51), row("d2", 80, 0.515), row("d2", 80, 0.525),
            row("d2", 80, 0.52),
            row("d1", 60, 0.60), row("d2", 60, 0.75), row("d2", 40, 0.9)]
    sd = noise(sets)
    assert 0.005 < sd < 0.012 and noise(sets[-3:]) is None
    t = {r["kg"]: r for r in trends(sets, sd)}
    assert t[80]["verdict"] == "same" and t[60]["verdict"] == "faster" and t[60]["change"] == 25.0
    assert "verdict" not in t[40]                                      # one workout: no trend
    drift = trends([row("d1", 70, 0.36), row("d2", 70, 0.34), row("d3", 70, 0.32)], 0.012)[0]
    assert drift["verdict"] == "same" and drift["since_first"][1] == "slower"   # small steps add up
    warm = dict(row("d2", 70, 0.21), warmup=True)
    assert "verdict" not in trends([row("d1", 70, 0.36), warm], 0.012)[0]       # hard set vs warm-up: not compared
    assert trends([row("d1", 70, 0.36), warm, row("d3", 70, 0.35)], 0.012)[0]["verdict"] == "same"


def test_exercise_page_rep_shape_recovers_travel():
    from vbt.exercises import rep_shape
    ph = 2 * np.pi * np.arange(16) / 16
    shape = np.zeros((16, 7))
    period, travel = 3.0, 0.40                                         # 40 cm down and up in 3 s
    shape[:, 6] = -travel / 2 * 2 * np.pi / period * np.sin(ph + 1.0) / 0.5
    y = rep_shape(shape, period, "top")
    assert abs(min(y) + 40) < 0.5 and y[0] == 0 == y[-1] and abs(max(y)) < 0.5
    assert abs(max(rep_shape(shape, period, "bottom")) - 40) < 0.5


def test_real_reps_leave_out_unlike_and_implausible_cycles():
    from vbt.fingerprint import real_reps
    rng = np.random.default_rng(3)
    lib = _print_library(rng)
    t, x, (a, b) = _motion("press", 5, 2.0, rng)
    far = lib.travel("Bench Press (Barbell)")
    reps = [{"t_start": a + 2 * i, "t_end": a + 2 * i + 2, "ok": i != 1, "rom": far} for i in range(6)]  # the 6th is idle
    assert [r["t_start"] for r in real_reps(lib, (t, x), reps, "Bench Press (Barbell)")] == [a, a + 4, a + 6, a + 8]
    assert len(real_reps(None, None, reps, "Bench Press (Barbell)")) == 5                       # no library: plausible ones
    reps[0]["rom"], reps[2]["rom"] = 2.5 * far, 0.3 * far                                       # mistracked travel
    assert [r["t_start"] for r in real_reps(lib, (t, x), reps, "Bench Press (Barbell)")] == [a + 6, a + 8]
