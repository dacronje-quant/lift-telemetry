"""AirPods as a second sensor (vbt.head; the motion physics are in test_airpods.py): reading, clock, counting, and earning the count."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from vbt import head as H
from vbt.ingest import ingest
from vbt.pipeline import run
from vbt.sensors import load_headphone, load_sensor
from vbt.synthetic import G, synth_set

EPOCH = 1793525926050
COUNTS = [6, 5, 7]


def _track(counts=COUNTS, rest_s=60.0, seed=5, noise=0.02):
    """One body going up and down: sets of squats with still rests between."""
    rng = np.random.default_rng(seed)
    t, acc, grav, now = [], [], [], 0.0
    for i, n in enumerate([0, *counts]):
        if n:
            d, _ = synth_set(n_reps=n, seed=seed, noise=noise)
            t.append(d["t"] + now); acc.append(d["acc"]); grav.append(d["grav"])
            now = t[-1][-1] + 0.01
        k = int(rest_s * 100)
        g = synth_set(n_reps=1, seed=seed)[0]["grav"][0]
        t.append(now + np.arange(k) / 100); acc.append(rng.normal(0, .2, (k, 3))); grav.append(np.tile(g, (k, 1)))
        now = t[-1][-1] + 0.01
    return np.concatenate(t), np.concatenate(acc), np.concatenate(grav)


def _csv(t, acc, grav, step=1, acc_div=G, grav_div=G, sign=1.0):
    df = pd.DataFrame({"seconds_elapsed": t})
    for i, a in enumerate("XYZ"):
        df[f"rotationRate{a}"] = 0.0
        df[f"gravity{a}"] = sign * grav[:, i] / grav_div
        df[f"acceleration{a}"] = sign * acc[:, i] / acc_div
    return df[::step].to_csv(index=False)


def _meta(epoch=EPOCH, std="false"):
    return ("device name,recording epoch time,recording timezone,platform,standardisation\n"
            f"Watch,{epoch},Europe/Stockholm,ios,{std}\n")


def _zip(path, **files):
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(f"{k}.csv", v)
    return path


def _log(exercise, counts=COUNTS):
    return (f"Day\nSunday, Nov 01, 2026 at 10:37am\n\n{exercise}\n"
            + "".join(f"Set {i + 1}: 60 kg x {n}\n" for i, n in enumerate(counts)))


@pytest.mark.parametrize("acc_div,unit", [(G, "g"), (1.0, "m/s2")])
@pytest.mark.parametrize("sign,std", [(1.0, "false"), (-1.0, "true")])
def test_units_and_signs_all_give_the_same_motion(tmp_path, acc_div, unit, sign, std):
    """Gravity comes in m/s^2, acceleration in g or m/s^2, axes flipped when standardised."""
    t, acc, grav = _track()
    z = _zip(tmp_path / "r.zip", Headphone=_csv(t, acc, grav, 4, acc_div, 1.0, sign), Metadata=_meta(std=std))
    df, info, _ = load_headphone(z)
    assert info["accel_unit"] == unit
    got = df[["accelerationX", "accelerationY", "accelerationZ"]].to_numpy()
    assert np.allclose(got, acc[::4] / G, atol=1e-6)
    assert np.allclose(df[["gravityX", "gravityY", "gravityZ"]].to_numpy(), grav[::4] / G, atol=1e-6)


def test_no_airpods_changes_nothing(tmp_path):
    t, acc, grav = _track()
    z = _zip(tmp_path / "r.zip", WristMotion=_csv(t, acc, grav), Metadata=_meta())
    assert load_headphone(z)[0] is None
    d = ingest(z, _log("Squat (Barbell)"), root=tmp_path / "s")
    assert not (d / H.FILE).exists() and "head" not in json.loads((d / "meta.json").read_text())
    out = run(d.name, root=tmp_path / "s", html=False, quiet=True)
    assert all("head" not in s and "watch_reps" not in s for s in out["sets"])


def test_airpods_without_watch_is_refused(tmp_path):
    """Else the AirPods would be read as a wrist."""
    z = _zip(tmp_path / "r.zip", Headphone=_csv(*_track(), 4), Metadata=_meta())
    with pytest.raises(ValueError, match="no watch motion"):
        ingest(z, _log("Squat (Barbell)"), root=tmp_path / "s")
    d = ingest(z, _log("Squat (Barbell)"), root=tmp_path / "s", placement="head")       # on purpose
    assert not (d / H.FILE).exists() and json.loads((d / "meta.json").read_text())["sensor_info"]["placement"] == "head"


@pytest.mark.parametrize("separate", [False, True])
def test_squats_counted_twice(tmp_path, separate):
    """AirPods inside the watch export, or their own recording started 20 s later."""
    t, acc, grav = _track()
    root = tmp_path / "s"
    if separate:
        late = t >= 20
        w = _zip(tmp_path / "w.zip", WristMotion=_csv(t, acc, grav), Metadata=_meta())
        p = _zip(tmp_path / "p.zip", Headphone=_csv(t[late] - 20, acc[late], grav[late], 4, G, 1.0),
                 Metadata=_meta(EPOCH + 20000))
        d = ingest(w, _log("Squat (Barbell)"), root=root, airpods_src=p)
        assert json.loads((d / "meta.json").read_text())["head"]["sync"]["offset_s"] == 20.0
    else:
        z = _zip(tmp_path / "r.zip", WristMotion=_csv(t, acc, grav),
                 Headphone=_csv(t, acc, grav, 4, G, 1.0), Metadata=_meta())
        d = ingest(z, _log("Squat (Barbell)"), root=root)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["sensor"].endswith("+ AirPods") and abs(meta["head"]["clock_check"]["lag_s"]) <= 0.2
    out = run(d.name, root=root, html=False, quiet=True)
    for s, n in zip(out["sets"], COUNTS):
        assert abs(s["head"]["count"] - n) <= 1 and s["head"]["travel_cm"] > 20
        assert s["sensor_reps"] == s["watch_reps"]          # nothing earned yet
    assert "AirPods and watch counted the same" in " ".join(out["findings"]["counts"])


def test_airpods_from_another_day_refused(tmp_path):
    t, acc, grav = _track()
    w = _zip(tmp_path / "w.zip", WristMotion=_csv(t, acc, grav), Metadata=_meta())
    p = _zip(tmp_path / "p.zip", Headphone=_csv(t, acc, grav, 4), Metadata=_meta(EPOCH + 86400000))
    with pytest.raises(ValueError, match="overlap"):
        ingest(w, _log("Squat (Barbell)"), root=tmp_path / "s", airpods_src=p)


def test_still_head_and_dropouts_give_no_count():
    t, acc, grav = _track([8])
    head = {"t": t, "acc": acc, "grav": grav}
    a, b = 60.0, float(t[-1]) - 60.0
    assert H.analyze(head, a, b, "squat", "Squat", 8)["count"]
    bench = H.analyze(head, a, b, "bench", "Bench Press", 8)
    assert bench["count"] is None and bench["travel_cm"] is not None
    gone = {**head, "valid": (t < a + 5) | (t > a + 10)}      # AirPods dropped out mid-set
    assert H.analyze(gone, a, b, "squat", "Squat", 8)["count"] is None
    assert H.analyze(head, t[-1] + 5, t[-1] + 30, "squat", "Squat", 8)["count"] is None


def test_head_profiles():
    assert H.head_profile("squat")["rest"] == "top"
    assert H.head_profile("deadlift")["floor"] is False
    assert H.head_profile("bodyweight", "Pull Up (Weighted)")["rest"] == "bottom"
    assert H.head_profile("bodyweight", "Push Ups")["rest"] == "top"
    assert H.head_profile("bodyweight", "Plank") is None
    assert H.head_profile("curl") is None and H.head_profile("bench") is None


def _checked(root, sid, sets, source="reviewed", label="Squat (Barbell)", **extra):
    d = root / sid
    d.mkdir(parents=True)
    (d / "analysis.json").write_text(json.dumps({"windows_source": source, "sets": [
        {"label": label, "logged_reps": n, "watch_reps": w, "head": {"count": h}, **extra} for n, w, h in sets]}))


def test_airpods_must_earn_the_count(tmp_path):
    good = [(5, 7, 5), (8, 8, 8)]
    _checked(tmp_path, "a", good)
    assert H.earned(tmp_path) == {}                       # one workout is not evidence
    _checked(tmp_path, "b", good, source="auto")
    assert H.earned(tmp_path) == {}                       # unchecked windows don't count
    _checked(tmp_path, "c", good)
    assert H.earned(tmp_path) == {"Squat (Barbell)": "count"}
    assert H.earned(tmp_path, exclude="c") == {}          # a workout can't vouch for itself
    _checked(tmp_path, "d", [(5, 5, 6)])
    assert H.earned(tmp_path) == {}                       # worse on any workout: watch stays


def test_one_sided_and_unsure_sets_never_earn(tmp_path):
    for sid in "ab":
        _checked(tmp_path / "x", sid, [(5, 12, 10)], per_unit=True)
        _checked(tmp_path / "y", sid, [(5, 7, 5)], reps_unsure=True)
    assert H.table(tmp_path / "x")["Squat (Barbell)"]["count"]["exact"] == 2
    assert H.earned(tmp_path / "x") == {} and H.table(tmp_path / "y") == {}


def test_earned_count_is_used(tmp_path, monkeypatch):
    t, acc, grav = _track()
    z = _zip(tmp_path / "r.zip", WristMotion=_csv(t, acc, grav), Headphone=_csv(t, acc, grav, 4, G, 1.0),
             Metadata=_meta())
    d = ingest(z, _log("Squat (Barbell)"), root=tmp_path / "s")
    monkeypatch.setattr(H, "earned", lambda *a, **k: {"Squat (Barbell)": "count"})
    real = H.analyze
    monkeypatch.setattr(H, "analyze", lambda *a: {**real(*a), "count": 9})
    out = run(d.name, root=tmp_path / "s", html=False, quiet=True)
    assert [s["sensor_reps"] for s in out["sets"]] == [9, 9, 9]
    assert all(s["head"]["used"] == "count" and s["watch_reps"] != 9 for s in out["sets"])


def test_sets_the_watch_cannot_see_teach_nothing(tmp_path):
    from vbt import library
    from vbt.workout import FEATURES
    d = tmp_path / "2026-12-31"
    d.mkdir()
    sets = [{"label": n, "key": "machine", "kg": 50, "logged_reps": 12,
             "features": {**dict.fromkeys(FEATURES, 1.0), "a_vert_rms": a}}
            for n, a in (("Leg Extension (Machine)", 0.2), ("Leg Press (Machine)", 1.2))]
    (d / "analysis.json").write_text(json.dumps({"windows_source": "reviewed", "sets": sets}))
    assert [r["label"] for r in library.load_rows(tmp_path, min_source="trusted")] == ["Leg Press (Machine)"]


def test_empty_heart_rate_file_is_ignored(tmp_path):
    z = _zip(tmp_path / "r.zip", WristMotion=_csv(*_track()), HeartRate="", Metadata=_meta())
    assert len(load_sensor(z)[0])


def test_no_learned_signal_that_is_far_off(monkeypatch):
    """A machine has no generic signal to beat; a learned one must still count about right."""
    from vbt import personal
    from vbt.workout import FEATURES

    def learned(err):
        row = {"label": "Lying Leg Curl (Machine)", "key": "machine", "reps": 12, "generic": None, "bouts": 1,
               "trials": {"gz/top": {"err": err, "n": 12}}, "features": [1.0] * len(FEATURES),
               "n_all": 12, "n_clean": 12, "rep_s": 2.0, "rom_m": 0.1, "rotation_deg": 5.0}
        ev = [{"session": d, "sets": [dict(row), dict(row)]} for d in ("2026-11-14", "2026-12-31")]
        monkeypatch.setattr(personal, "load_evidence", lambda *a, **k: ev)
        return personal.profiles()["Lying Leg Curl (Machine)"]["learned"]

    assert learned(0) and not learned(5)


def test_separate_airpods_without_a_start_time_are_refused(tmp_path):
    t, acc, grav = _track()
    w = _zip(tmp_path / "w.zip", WristMotion=_csv(t, acc, grav), Metadata=_meta())
    p = _zip(tmp_path / "p.zip", Headphone=_csv(t, acc, grav, 4))
    with pytest.raises(ValueError, match="no start time"):
        ingest(w, _log("Squat (Barbell)"), root=tmp_path / "s", airpods_src=p)
