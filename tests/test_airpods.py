import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbt.sensors import G, load_sensor, load_headphone, align_secondary_clock
from vbt.ingest import ingest, add_airpods
from vbt.head_motion import (
    HEAD_FEATURES,
    has_head,
    upright_reference,
    head_tilt_series,
    head_features,
    head_prior_penalty,
    head_edge_range,
    filter_deadlift_floor_contacts,
    is_walking_head,
    head_channels,
)
from vbt.head import trim
from vbt.workout import analyze_set, known_count
from vbt.align import candidate_runs, align_sets
from vbt import fingerprint as F
from vbt import personal as P
from vbt import pipeline


def _make_csv_bytes(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _meta_csv(epoch_ms, standardisation="false", platform="ios", device="iPhone16,2", sensors="WristMotion|Headphone"):
    return (
        "version,device name,recording epoch time,recording time,recording timezone,platform,appVersion,device id,sensors,sampleRateMs,standardisation\n"
        f"4,{device},{int(epoch_ms)},2026-12-31_09-00-00,Europe/Stockholm,{platform},1.69,DEV-1,{sensors},0,{standardisation}\n"
    ).encode("utf-8")


def _synth_wave(t, t0, t1, n_reps, amp_m, grav_vec, phase=0.0):
    """Vertical sinusoidal displacement inside [t0, t1] -> (acc_g, grav_unit, gyro)."""
    n = len(t)
    g = np.tile(np.asarray(grav_vec, float), (n, 1))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    acc = np.zeros((n, 3))
    gyro = np.zeros((n, 3))
    m = (t >= t0) & (t <= t1)
    if np.any(m) and amp_m > 0:
        dur = t1 - t0
        omega = 2.0 * np.pi * n_reps / dur
        tau = t[m] - t0
        # p(tau) = -0.5 * amp_m * cos(omega * tau + phase) -> a_up = 0.5 * amp_m * omega^2 * cos(...)
        a_up_ms2 = 0.5 * amp_m * (omega ** 2) * np.cos(omega * tau + phase)
        # vertical_acceleration = -dot(acc, g_hat) -> acc along -g_hat
        acc[m] = (-a_up_ms2[:, None] / G) * g[m]
    return acc, g, gyro


def _sensor_df(t, acc_g, grav_unit, gyro, epoch0_ns=None, grav_scale=1.0, accel_scale=1.0,
               sign=1.0, locations=None, include_gyro=True):
    d = {}
    if epoch0_ns is not None:
        d["time"] = (epoch0_ns + np.round(t * 1e9)).astype(np.int64)
    d["seconds_elapsed"] = t
    if include_gyro:
        d["rotationRateX"] = gyro[:, 0]
        d["rotationRateY"] = gyro[:, 1]
        d["rotationRateZ"] = gyro[:, 2]
    d["gravityX"] = sign * grav_scale * grav_unit[:, 0]
    d["gravityY"] = sign * grav_scale * grav_unit[:, 1]
    d["gravityZ"] = sign * grav_scale * grav_unit[:, 2]
    d["accelerationX"] = sign * accel_scale * acc_g[:, 0]
    d["accelerationY"] = sign * accel_scale * acc_g[:, 1]
    d["accelerationZ"] = sign * accel_scale * acc_g[:, 2]
    if locations is not None:
        d["devicelocation"] = locations
    return pd.DataFrame(d)


def _dual_data_dict(t, w_acc_g, w_grav, w_gyro, h_acc_g, h_grav, h_gyro, h_valid=None):
    head = {"t": t.copy(), "acc": h_acc_g * G, "grav": h_grav * G, "gyro": h_gyro.copy()}
    if h_valid is not None:
        head["valid"] = np.asarray(h_valid, bool)
    return {
        "t": t.copy(),
        "acc": w_acc_g * G,
        "grav": w_grav * G,
        "gyro": w_gyro.copy(),
        "head": head,
    }


# ------------------------------------------------------------------ 1. Sensor Logger Headphone.csv parsing
def test_headphone_csv_units_and_standardisation(tmp_path):
    t = np.arange(0, 20.0, 0.02)
    acc_g, grav_u, gyro = _synth_wave(t, 4.0, 16.0, 5, 0.50, [0.0, 0.0, -1.0])
    epoch0_ms = 1798704000000
    locs = ["left" if i < len(t) // 2 else "right" for i in range(len(t))]

    # standardisation=false: Sensor Logger Headphone.csv has gravity in m/s^2, accel in g, Apple sign
    z_unstd = tmp_path / "hp_unstd.zip"
    with zipfile.ZipFile(z_unstd, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(epoch0_ms, standardisation="false", sensors="Headphone"))
        df_unstd = _sensor_df(t, acc_g, grav_u, gyro, epoch0_ns=epoch0_ms * 1_000_000,
                              grav_scale=G, accel_scale=1.0, sign=1.0, locations=locs)
        z.writestr("Headphone.csv", _make_csv_bytes(df_unstd))

    # standardisation=true: both gravity and accel in m/s^2, Android specific_force sign (-1)
    z_std = tmp_path / "hp_std.zip"
    with zipfile.ZipFile(z_std, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(epoch0_ms, standardisation="true", sensors="Headphone"))
        df_std = _sensor_df(t, acc_g, grav_u, gyro, epoch0_ns=epoch0_ms * 1_000_000,
                            grav_scale=G, accel_scale=G, sign=-1.0, locations=locs)
        z.writestr("Headphone.csv", _make_csv_bytes(df_std))

    df1, info1 = load_sensor(z_unstd)
    df2, info2 = load_sensor(z_std)
    assert info1["format"] == "sensorlogger-headphone" and info1["placement"] == "head"
    assert info1["headphone_locations"] == ["left", "right"]
    assert info2["format"] == "sensorlogger-headphone" and info2["standardised"] is True
    for col in ("gravityX", "gravityY", "gravityZ", "accelerationX", "accelerationY", "accelerationZ"):
        assert np.allclose(df1[col].to_numpy(), df2[col].to_numpy(), atol=1e-5)
    assert np.allclose(np.linalg.norm(df1[["gravityX", "gravityY", "gravityZ"]].to_numpy(), axis=1), 1.0, atol=1e-5)


def test_headphone_csv_missing_gyro_and_temp_copy(tmp_path):
    t = np.arange(0, 10.0, 0.04)
    acc_g, grav_u, gyro = _synth_wave(t, 2.0, 8.0, 3, 0.40, [0.0, 0.0, -1.0])
    z_path = tmp_path / "temp_hp.zip"
    with zipfile.ZipFile(z_path, "w") as z:
        df = _sensor_df(t, acc_g, grav_u, gyro, grav_scale=G, accel_scale=1.0, include_gyro=False)
        z.writestr("Headphone.csv.aB12", _make_csv_bytes(df))
    hp_df, hinfo, _ = load_headphone(z_path)
    assert hp_df is not None
    assert hinfo["has_gyro"] is False
    assert np.allclose(hp_df[["rotationRateX", "rotationRateY", "rotationRateZ"]].to_numpy(), 0.0)


# ------------------------------------------------------------------ 2. Single-zip, two-zip epoch sync & add_airpods
def test_ingest_single_zip_and_two_zip_clock_sync(tmp_path):
    fs = 50.0
    t = np.arange(0, 40.0, 1.0 / fs)
    w_acc, w_g, w_gy = _synth_wave(t, 10.0, 26.0, 5, 0.55, [0.7, 0.0, -0.7])
    h_acc, h_g, h_gy = _synth_wave(t, 10.0, 26.0, 5, 0.50, [0.0, 0.0, -1.0])
    epoch0_ms = 1798704000000
    log_text = "Full Body\n\nSquat (Barbell)\nSet 1: 80 kg x 5\n"

    # Case A: Single zip containing both WristMotion.csv and Headphone.csv
    z_both = tmp_path / "both.zip"
    with zipfile.ZipFile(z_both, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(epoch0_ms, sensors="WristMotion|Headphone"))
        z.writestr("WristMotion.csv", _make_csv_bytes(_sensor_df(t, w_acc, w_g, w_gy, epoch0_ns=epoch0_ms * 1_000_000)))
        z.writestr("Headphone.csv", _make_csv_bytes(
            _sensor_df(t, h_acc, h_g, h_gy, epoch0_ns=epoch0_ms * 1_000_000, grav_scale=G)
        ))
    d1 = ingest(z_both, log_text, root=tmp_path / "sessions", session_id="2026-12-31-a")
    assert (d1 / "sensor_25hz.csv.gz").exists() and (d1 / "head_25hz.csv.gz").exists()
    meta1 = json.loads((d1 / "meta.json").read_text())
    assert "AirPods" in meta1["sensor"]
    assert meta1["head"]["sync"]["method"] == "epoch_ns"
    assert abs(meta1["head"]["sync"]["offset_s"]) < 0.05

    # Case B: Separate Watch zip and AirPods zip (AirPods started 8.0 s later)
    offset_s = 8.0
    t_hp = np.arange(0, 32.0, 1.0 / fs)
    h_acc2, h_g2, h_gy2 = _synth_wave(t_hp + offset_s, 10.0, 26.0, 5, 0.50, [0.0, 0.0, -1.0])
    z_watch = tmp_path / "watch.zip"
    with zipfile.ZipFile(z_watch, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(epoch0_ms, platform="watchos", device="Watch7.20", sensors="WristMotion"))
        z.writestr("WristMotion.csv", _make_csv_bytes(_sensor_df(t, w_acc, w_g, w_gy, epoch0_ns=epoch0_ms * 1_000_000)))
    z_hp = tmp_path / "airpods.zip"
    hp_epoch_ms = epoch0_ms + int(offset_s * 1000)
    with zipfile.ZipFile(z_hp, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(hp_epoch_ms, platform="ios", device="iPhone16,2", sensors="Headphone"))
        z.writestr("Headphone.csv", _make_csv_bytes(
            _sensor_df(t_hp, h_acc2, h_g2, h_gy2, epoch0_ns=hp_epoch_ms * 1_000_000, grav_scale=G)
        ))
    d2 = ingest(z_watch, log_text, root=tmp_path / "sessions", session_id="2026-12-31-b", airpods_src=z_hp)
    meta2 = json.loads((d2 / "meta.json").read_text())
    assert abs(meta2["head"]["sync"]["offset_s"] - offset_s) < 0.05
    _, _, _, loaded = pipeline.load_session("2026-12-31-b", root=tmp_path / "sessions")
    assert has_head(loaded, 10.0, 26.0)
    hf = head_features(loaded, 10.0, 26.0)
    assert hf["head_wrist_corr"] > 0.85

    # Case C: Non-overlapping date raises ValueError
    z_bad = tmp_path / "wrong_day.zip"
    wrong_epoch_ms = epoch0_ms + 86_400_000
    with zipfile.ZipFile(z_bad, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(wrong_epoch_ms, sensors="Headphone"))
        z.writestr("Headphone.csv", _make_csv_bytes(
            _sensor_df(t_hp, h_acc2, h_g2, h_gy2, epoch0_ns=wrong_epoch_ms * 1_000_000, grav_scale=G)
        ))
    with pytest.raises(ValueError, match="does not overlap"):
        ingest(z_watch, log_text, root=tmp_path / "sessions", session_id="2026-12-31-bad", airpods_src=z_bad)

    # Case D: Attach AirPods later via add_airpods
    d3 = ingest(z_watch, log_text, root=tmp_path / "sessions", session_id="2026-12-31-c")
    assert not (d3 / "head_25hz.csv.gz").exists()
    add_airpods("2026-12-31-c", z_hp, root=tmp_path / "sessions")
    assert (d3 / "head_25hz.csv.gz").exists()
    meta3 = json.loads((d3 / "meta.json").read_text())
    assert "AirPods" in meta3["sensor"]


# ------------------------------------------------------------------ 3. Upright reference tilt invariance & dropout
def test_upright_reference_invariant_to_earbud_tilt_and_dropout():
    t = np.arange(0, 120.0, 0.04)
    # Earbud sits at a 20 deg tilt in the ear canal when standing upright
    theta = np.radians(20.0)
    g_up = np.array([0.0, np.sin(theta), -np.cos(theta)])
    # Supine bench press rotates head 90 deg back around X
    g_lying = np.array([0.0, np.cos(theta), np.sin(theta)])
    grav = np.tile(g_up, (len(t), 1))
    grav[(t >= 80.0) & (t <= 105.0)] = g_lying
    acc = np.zeros((len(t), 3))
    valid = np.ones(len(t), bool)
    valid[(t >= 40.0) & (t <= 60.0)] = False  # AirPods removed mid-session

    data = _dual_data_dict(t, acc, grav, np.zeros_like(acc), acc, grav, np.zeros_like(acc), h_valid=valid)
    ref = upright_reference(data["head"])
    assert np.degrees(np.arccos(np.clip(ref @ g_up, -1, 1))) < 2.0
    tilt = head_tilt_series(data["head"], ref)
    assert np.median(tilt[(t >= 5.0) & (t <= 30.0)]) < 3.0
    assert abs(np.median(tilt[(t >= 82.0) & (t <= 103.0)]) - 90.0) < 3.0

    # Dropout guard: covered sets have head, uncovered dropout set falls back cleanly
    assert has_head(data, 5.0, 30.0) is True
    assert has_head(data, 42.0, 58.0) is False
    assert head_features(data, 42.0, 58.0) is None


# ------------------------------------------------------------------ 4. Zero-shot posture & coupling disambiguation
def test_zero_shot_posture_and_coupling_penalties():
    t = np.arange(0, 120.0, 0.04)
    g_up = np.array([0.0, 0.0, -1.0])
    g_supine = np.array([0.0, 1.0, 0.0])

    # Bench set at [20, 36]: supine head, stationary head, wrist moves 40 cm
    w_acc, w_g, w_gy = _synth_wave(t, 20.0, 36.0, 6, 0.42, [0.8, 0.0, -0.6])
    h_acc = np.zeros((len(t), 3))
    h_g = np.tile(g_up, (len(t), 1))
    h_g[(t >= 18.0) & (t <= 38.0)] = g_supine
    # Squat set at [60, 78]: upright head moving 55 cm in phase with wrist
    sq_w_acc, _, _ = _synth_wave(t, 60.0, 78.0, 5, 0.58, [0.7, 0.0, -0.7])
    sq_h_acc, _, _ = _synth_wave(t, 60.0, 78.0, 5, 0.55, g_up)
    w_acc += sq_w_acc
    h_acc += sq_h_acc
    # Deadlift set at [90, 108]: upright->hinge tilt swing + vertical head travel
    dl_w_acc, _, _ = _synth_wave(t, 90.0, 108.0, 5, 0.55, [-0.95, 0.0, -0.3])
    dl_h_acc, _, _ = _synth_wave(t, 90.0, 108.0, 5, 0.40, g_up)
    w_acc += dl_w_acc
    h_acc += dl_h_acc
    m_dl = (t >= 90.0) & (t <= 108.0)
    ang_dl = np.radians(25.0 + 25.0 * np.sin(2 * np.pi * 5 * (t[m_dl] - 90.0) / 18.0))
    h_g[m_dl] = np.column_stack([np.zeros(np.sum(m_dl)), np.sin(ang_dl), -np.cos(ang_dl)])

    data = _dual_data_dict(t, w_acc, w_g, w_gy, h_acc, h_g, np.zeros_like(h_acc))

    hf_bench = head_features(data, 20.0, 36.0)
    assert hf_bench["posture"] == "lying"
    assert head_prior_penalty(hf_bench, "bench", "Bench Press (Barbell)") == 0.0
    assert head_prior_penalty(hf_bench, "pulldown", "Lat Pulldown (Cable)") > 0.25
    assert head_prior_penalty(hf_bench, "squat", "Squat (Barbell)") > 0.30

    hf_squat = head_features(data, 60.0, 78.0)
    assert hf_squat["posture"] == "upright" and hf_squat["head_wrist_corr"] > 0.85
    assert head_prior_penalty(hf_squat, "squat", "Squat (Barbell)") == 0.0
    assert head_prior_penalty(hf_squat, "pulldown", "Lat Pulldown (Cable)") > 0.20
    assert head_prior_penalty(hf_squat, "curl", "Hammer Curl (Dumbbell)") > 0.20
    assert head_prior_penalty(hf_squat, "bench", "Bench Press (Barbell)") > 0.30

    hf_dl = head_features(data, 90.0, 108.0)
    assert hf_dl["posture"] == "hinging"
    assert head_prior_penalty(hf_dl, "deadlift", "Deadlift (Barbell)") == 0.0
    assert head_prior_penalty(hf_squat, "machine", "Lying Leg Curl (Machine)") > 0        # head travels


# ------------------------------------------------------------------ 5. Edge-cycle rejection & deadlift pre-pull jolt
def test_squat_walkout_bench_situp_and_deadlift_prepull_filter():
    fs = 50.0
    t = np.arange(0, 60.0, 1.0 / fs)
    g_up = np.array([0.0, 0.0, -1.0])

    # Squat: 5 real reps [13..28] + 1 walk-out cycle [10..13] where wrist moves 55 cm but head stays flat
    # phase=pi starts at top (rest) so 6 full periods have exactly 6 bottom turnarounds.
    w_acc, w_g, w_gy = _synth_wave(t, 10.0, 28.0, 6, 0.55, [0.7, 0.0, -0.7], phase=np.pi)
    h_acc, h_g, h_gy = _synth_wave(t, 13.0, 28.0, 5, 0.52, g_up, phase=np.pi)
    data_sq = _dual_data_dict(t, w_acc, w_g, w_gy, h_acc, h_g, h_gy)
    res_sq = analyze_set(data_sq, 9.0, 29.0, "squat", fs=fs)
    assert res_sq["rep_count"] == 6
    assert known_count(res_sq) is None                       # recorded, not applied: it must earn that
    assert trim(data_sq, res_sq, 9.0, 29.0, "squat", 6) == 5
    assert trim(data_sq, {**res_sq, "edge_range": (1, 6)}, 9.0, 29.0, "squat", 5) == 5    # not dropped twice
    assert trim(data_sq, res_sq, 9.0, 29.0, "curl", 6) is None

    # Bench: 5 real reps [13..28] while supine + 1 setup cycle [10..13] while still upright
    w_acc_b, w_g_b, w_gy_b = _synth_wave(t, 10.0, 28.0, 6, 0.40, [0.8, 0.0, -0.6], phase=np.pi)
    h_g_b = np.tile(g_up, (len(t), 1))
    h_g_b[(t >= 13.0) & (t <= 29.0)] = np.array([0.0, 1.0, 0.0])  # lying flat only after t=13
    data_b = _dual_data_dict(t, w_acc_b, w_g_b, w_gy_b, np.zeros_like(w_acc_b), h_g_b, np.zeros_like(w_acc_b))
    res_b = analyze_set(data_b, 9.0, 29.0, "bench", fs=fs)
    assert res_b["rep_count"] == 6
    assert trim(data_b, res_b, 9.0, 29.0, "bench", 6) == 5

    # Deadlift pre-pull floor jolt: bar rolled/dropped at t=11 (no head rise), then 3 real pulls ending at 16, 21, 26
    h_acc_dl, h_g_dl, h_gy_dl = _synth_wave(t, 13.0, 26.0, 3, 0.45, g_up)
    data_dl = _dual_data_dict(t, np.zeros_like(h_acc_dl), h_g_dl, h_gy_dl, h_acc_dl, h_g_dl, h_gy_dl)
    filtered = filter_deadlift_floor_contacts(data_dl, [11.0, 16.0, 21.0, 26.0], 10.0, 27.0)
    assert filtered == [16.0, 21.0, 26.0]


# ------------------------------------------------------------------ 6. Head-primary pull-ups & walking noise
def test_pullup_head_primary_and_walking_rejection():
    fs = 50.0
    t = np.arange(0, 60.0, 1.0 / fs)
    g_up = np.array([0.0, 0.0, -1.0])
    # Hands anchored to pull-up bar (zero wrist travel), head moves 45 cm vertically for 6 reps
    w_acc = np.zeros((len(t), 3))
    w_g = np.tile(np.array([0.95, 0.0, -0.3]), (len(t), 1))
    w_g /= np.linalg.norm(w_g, axis=1, keepdims=True)
    h_acc, h_g, h_gy = _synth_wave(t, 10.0, 28.0, 6, 0.45, g_up)
    data = _dual_data_dict(t, w_acc, w_g, np.zeros_like(w_acc), h_acc, h_g, h_gy)

    runs = candidate_runs(data, fs=25.0)
    assert any(r.channel == "head_pos" for r in runs)
    res = analyze_set(data, 9.0, 29.0, "bodyweight", fs=fs, label="Pull Up")
    assert res["source_sensor"] == "head" and res["channel"] == "head_pos"
    assert res["rep_count"] == 6 and res["mean_velocity"] > 0.20

    aligned = align_sets(data, [{"exercise_key": "bodyweight", "label": "Pull Up", "reps": 6}], runs=runs, fs=25.0)
    assert aligned[0]["skipped"] is False and abs(aligned[0]["n_sensed"] - 6) <= 1

    # Walking head-bob: ~2.0 Hz, 4 cm vertical oscillation -> rejected as walking
    walk_acc, walk_g, walk_gy = _synth_wave(t, 35.0, 50.0, 30, 0.04, g_up)
    walk_head = {"t": t, "acc": walk_acc * G, "grav": walk_g * G, "gyro": walk_gy}
    assert is_walking_head(walk_head, 36.0, 49.0) is True
    assert is_walking_head(data["head"], 10.0, 28.0) is False


# ------------------------------------------------------------------ 7. Multi-sensor fingerprints, personal & report
def test_multisensor_fingerprints_personal_and_full_pipeline_report(tmp_path):
    fs = 25.0
    t = np.arange(0, 80.0, 1.0 / fs)
    g_up = np.array([0.0, 0.0, -1.0])
    g_supine = np.array([0.0, 1.0, 0.0])

    # Two sets with IDENTICAL wrist motion, distinguished ONLY by AirPods head posture/motion:
    # Set 1 [10..26]: Bench Press (supine stationary head)
    # Set 2 [45..61]: Squat (upright moving head)
    w_acc1, w_g, w_gy = _synth_wave(t, 10.0, 26.0, 5, 0.45, [0.7, 0.0, -0.7])
    w_acc2, _, _ = _synth_wave(t, 45.0, 61.0, 5, 0.45, [0.7, 0.0, -0.7])
    w_acc = w_acc1 + w_acc2
    h_acc, h_g, h_gy = _synth_wave(t, 45.0, 61.0, 5, 0.45, g_up)
    h_g[(t >= 8.0) & (t <= 28.0)] = g_supine
    data = _dual_data_dict(t, w_acc, w_g, w_gy, h_acc, h_g, h_gy)

    ch = F.channels(data)
    h_ch = head_channels(data["head"], ch[0])
    p_bench = F.window_print_with_head(ch, h_ch, 10.0, 26.0)
    p_squat = F.window_print_with_head(ch, h_ch, 45.0, 61.0)
    assert p_bench is not None and p_squat is not None
    assert p_bench["head_shape"].shape == (16, 4)
    # Round-trip encode/decode
    dec = F.decode_head(F.encode_head(p_bench["head_shape"]))
    assert np.allclose(dec, p_bench["head_shape"], atol=0.05)

    # Library with mixed watch-only and watch+AirPods rows separates identical-wrist sets via head_shape
    lib = F.Library([
        ("d1", 1, "Bench Press (Barbell)", p_bench["shape"], p_bench["period_s"], p_bench["head_shape"]),
        ("d1", 2, "Squat (Barbell)", p_squat["shape"], p_squat["period_s"], p_squat["head_shape"]),
        ("d0", 1, "Bench Press (Barbell)", p_bench["shape"], p_bench["period_s"], None),  # watch-only history
    ])
    ranked_b = lib.rank(p_bench["shape"], head_shape=p_bench["head_shape"])
    ranked_s = lib.rank(p_squat["shape"], head_shape=p_squat["head_shape"])
    assert ranked_b[0][1] == "Bench Press (Barbell)"
    assert ranked_s[0][1] == "Squat (Barbell)"

    # Full ingest + pipeline.run + HTML report + review/overview/zoom PNGs
    epoch0_ms = 1798704000000
    z_both = tmp_path / "session.zip"
    with zipfile.ZipFile(z_both, "w") as z:
        z.writestr("Metadata.csv", _meta_csv(epoch0_ms))
        z.writestr("WristMotion.csv", _make_csv_bytes(_sensor_df(t, w_acc, w_g, w_gy, epoch0_ns=epoch0_ms * 1_000_000)))
        z.writestr("Headphone.csv", _make_csv_bytes(
            _sensor_df(t, h_acc, h_g, h_gy, epoch0_ns=epoch0_ms * 1_000_000, grav_scale=G)
        ))
    log_text = "Upper Lower\n\nBench Press (Barbell)\nSet 1: 70 kg x 5\n\nSquat (Barbell)\nSet 1: 90 kg x 5\n"
    sess_root = tmp_path / "sessions"
    d = ingest(z_both, log_text, root=sess_root, session_id="2026-12-31")
    (d / "sets.json").write_text(json.dumps({
        "source": "reviewed",
        "sets": [
            {"log_index": 1, "skipped": False, "t_start": 9.5, "t_end": 26.5},
            {"log_index": 2, "skipped": False, "t_start": 44.5, "t_end": 61.5},
        ],
    }))

    out = pipeline.run("2026-12-31", root=sess_root, html=False, quiet=True, learning=False)
    assert out["meta"]["head"] is not None
    assert out["sets"][0]["head"]["posture"] == "lying"
    assert out["sets"][1]["head"]["posture"] == "upright"
    assert "hpos" in out["sets"][0]["trace"] and "htilt" in out["sets"][0]["trace"]

    # Check personal evidence includes head_features and head_pos trials
    ev = json.loads((d / "evidence.json").read_text())
    assert len(ev["sets"][0]["head_features"]) == len(HEAD_FEATURES)
    assert "head_pos/top" in ev["sets"][0]["trials"]

    # Check HTML report & review/overview/zoom PNGs render without error
    html_path = pipeline.build_html(out, tmp_path / "report.html")
    assert html_path.exists() and "AirPods head" in html_path.read_text(encoding="utf-8")
    rev_png, _ = pipeline.review_png("2026-12-31", tmp_path / "rev.png", root=sess_root)
    ov_png = pipeline.overview_png("2026-12-31", tmp_path / "ov.png", root=sess_root)
    from vbt.zoom import zoom_png
    z_png = zoom_png("2026-12-31", tmp_path / "z.png", [(8.0, 28.0)], root=sess_root)
    assert rev_png.exists() and ov_png.exists() and z_png.exists()


def test_real_head_angles_from_the_first_recording():
    """2026-12-31: looking down is not lying down, and the head is held up on the leg curl."""
    base = {"head_tilt_range_deg": 20.0, "head_rom_cm": 4.0, "head_wrist_rom_ratio": 0.2, "head_wrist_corr": 0.1}
    down, bench = {**base, "head_tilt_deg": 62.0}, {**base, "head_tilt_deg": 107.0}
    assert head_prior_penalty(down, "curl", "Hammer Curl") == 0.0 < head_prior_penalty(bench, "curl", "Hammer Curl")
    assert head_prior_penalty({**base, "head_tilt_deg": 25.0}, "machine", "Lying Leg Curl (Machine)") == 0.0
    assert head_prior_penalty(bench, "bench", "Bench Press") == 0.0


def test_head_shapes_wait_for_two_workouts(tmp_path):
    shape = np.random.default_rng(1).normal(size=(F.POINTS, len(F.CHANNELS)))
    head = np.zeros((F.POINTS, 4))
    def db(*with_head):
        return {f"d{i}": {"source": "x", "prints": [
            {"set": k, "exercise": ex, "period_s": 2.0, "shape": F.encode(shape * (k + 1) / 4),
             **({"head_shape": F.encode_head(head)} if i in with_head else {})}
            for k, ex in enumerate(("Squat (Barbell)", "Bench Press (Barbell)"))]} for i in range(3)}
    p = tmp_path / "fingerprints.json"
    p.write_text(json.dumps({"sessions": db(0)}))
    assert not F.load(tmp_path, path=p).has_head.any()
    p.write_text(json.dumps({"sessions": db(0, 1)}))
    assert F.load(tmp_path, path=p).has_head.sum() == 4
