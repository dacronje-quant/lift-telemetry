"""Comprehensive tests for all ultimate lift-telemetry modules and integrations."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from vbt import synth_set

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ helper: minimal Motra .xlsx
def _make_motra_xlsx_bytes():
    """Build a valid minimal Motra multi-workout block .xlsx using stdlib zipfile."""
    rows = [
        ["Full Body Motra"],
        ["Workout Start", "2026-12-01 09:00:00"],
        ["Workout End", "2026-12-01 10:02:00"],
        ["Total Duration", "3720"],
        ["Burned Calories", "455"],
        ["Total TVL", "8200"],
        ["Effort", "8"],
        ["Avg HR", "134"],
        ["Note", "Strong morning session"],
        ["Heart Rate Zones"],
        ["Zone 1", "Zone 2", "Zone 3", "Zone 4", "Zone 5"],
        ["600", "1400", "1000", "520", "200"],
        [],
        ["All Sets"],
        ["Exercise", "Weight (kg)", "Reps", "Time", "Distance", "Rest", "Effort", "Muscles", "Note", "Set Type", "Auto Detected"],
        ["Bench Press (Barbell)", "80", "6", "0", "0", "120", "8", "Chest, Triceps", "clean", "working", "true"],
        ["Bench Press (Barbell)", "80", "5", "0", "0", "150", "9", "Chest, Triceps", "hard last rep", "working", "true"],
        ["Squat (Barbell)", "100", "5", "0", "0", "180", "8.5", "Quads, Glutes", "", "working", "true"],
    ]
    shared = []
    idx_map = {}

    def s_idx(val):
        if val not in idx_map:
            idx_map[val] = len(shared)
            shared.append(val)
        return idx_map[val]

    def col_letter(c):
        return chr(ord("A") + c)

    sheet_rows = []
    for r_i, row in enumerate(rows, 1):
        cells = []
        for c_i, val in enumerate(row):
            ref = f"{col_letter(c_i)}{r_i}"
            cells.append(f'<c r="{ref}" t="s"><v>{s_idx(str(val))}</v></c>')
        sheet_rows.append(f'<row r="{r_i}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + "".join(f"<si><t>{v.replace('&', '&amp;').replace('<', '&lt;')}</t></si>" for v in shared)
        + "</sst>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Workouts" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


# ------------------------------------------------------------------ 1. auto-superset align
def test_align_auto_supersets_preserves_order():
    from vbt.align import detect_sets, evaluate_alignment
    rng = np.random.default_rng(7)
    # Build an interleaved recording: A1 B1 A2 B2 with distinct wrist orientations
    parts, t0, true_a, true_b = [], 0.0, [], []
    spec = [("A", 6, [0, 0, 9.81]), ("B", 8, [9.81, 0, 0]), ("A", 6, [0, 0, 9.81]), ("B", 8, [9.81, 0, 0])]
    for kind, n, gv in spec:
        d, _ = synth_set(n_reps=n, seed=n + (10 if kind == "A" else 20))
        d["grav"] = np.tile(gv, (len(d["t"]), 1))
        if kind == "A":
            true_a.append({"t_start": t0, "t_end": t0 + d["t"][-1]})
        else:
            true_b.append({"t_start": t0, "t_end": t0 + d["t"][-1]})
        parts.append({k: (d[k] + t0 if k == "t" else d[k]) for k in d})
        t0 += d["t"][-1] + 0.01
        rt = np.arange(0, 35.0, 0.01)
        rest = {"t": rt + t0, "acc": rng.normal(0, 0.05, (len(rt), 3)), "grav": np.tile([0, 9.81, 0], (len(rt), 1))}
        parts.append(rest)
        t0 += 35.0
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "acc", "grav")}
    logged = [
        {"exercise": "A Lift", "label": "A Lift", "canon": "A Lift", "exercise_key": "bench", "reps": 6, "kg": 60.0},
        {"exercise": "A Lift", "label": "A Lift", "canon": "A Lift", "exercise_key": "bench", "reps": 6, "kg": 60.0},
        {"exercise": "B Lift", "label": "B Lift", "canon": "B Lift", "exercise_key": "squat", "reps": 8, "kg": 40.0},
        {"exercise": "B Lift", "label": "B Lift", "canon": "B Lift", "exercise_key": "squat", "reps": 8, "kg": 40.0},
    ]
    found, _ = detect_sets(data, logged, auto_supersets=True)
    truth = true_a + true_b
    ev = evaluate_alignment(found, truth)
    assert ev["recall"] == 1.0


# ------------------------------------------------------------------ 2. calibrate (Map Once)
def test_calibrate_map_once_roundtrip(tmp_path):
    from vbt.calibrate import calibrate_from_window, load_calibrated, remove_calibrated, calibrated_rows, dtw_distance
    data, _ = synth_set(n_reps=6, seed=4)
    data["gyro"] = np.zeros_like(data["acc"])
    cal_path = tmp_path / "calibrated_exercises.json"
    entry = calibrate_from_window(data, data["t"][0] + 0.2, data["t"][-1] - 0.2, "Cable Unicorn Press", 6,
                                  muscles=["chest", "triceps"], path=cal_path)
    assert entry["name"] == "Cable Unicorn Press"
    assert entry["channel"] in ("pos", "gx", "gy", "gz", "pca1")
    assert len(load_calibrated(cal_path)) == 1
    rows = calibrated_rows(cal_path)
    assert len(rows) == 1 and rows[0]["calibrated"] is True
    assert dtw_distance([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]) == pytest.approx(0.0, abs=1e-6)
    assert remove_calibrated("Cable Unicorn Press", path=cal_path) is True
    assert load_calibrated(cal_path) == {}


# ------------------------------------------------------------------ 3. fatigue / form / HR
def test_fatigue_failure_score_and_form():
    from vbt.fatigue import compute_failure_score, analyze_form, compute_hr_zones, set_hr_stats
    reps = [
        {"n": 1, "mean_velocity": 0.80, "peak_velocity": 1.1, "rom": 0.45, "concentric_s": 0.60, "eccentric_s": 1.2, "rep_s": 1.8, "rotation_deg": 10.0, "ok": True},
        {"n": 2, "mean_velocity": 0.72, "peak_velocity": 1.0, "rom": 0.44, "concentric_s": 0.70, "eccentric_s": 1.2, "rep_s": 1.9, "rotation_deg": 11.0, "ok": True},
        {"n": 3, "mean_velocity": 0.56, "peak_velocity": 0.8, "rom": 0.43, "concentric_s": 0.90, "eccentric_s": 1.1, "rep_s": 2.0, "rotation_deg": 12.0, "ok": True},
        {"n": 4, "mean_velocity": 0.36, "peak_velocity": 0.55, "rom": 0.34, "concentric_s": 1.35, "eccentric_s": 0.5, "rep_s": 1.85, "rotation_deg": 28.0, "ok": True},
    ]
    fl = compute_failure_score(reps, "bench", hr_stats={"start_bpm": 110, "peak_bpm": 158, "delta_bpm": 48})
    assert 60 <= fl["score"] <= 100
    assert 0.0 <= fl["estimated_rir"] <= 6.0
    assert fl["effective_reps"] >= 1
    assert fl["zone"] in ("near_failure", "true_failure", "hypertrophy")

    fm = analyze_form(reps)
    assert 0 <= fm["form_score"] <= 100
    assert fm["slips"]  # should flag ROM shortening / grind / rotation instability

    t = np.arange(0, 60, 1.0)
    bpm = np.linspace(110, 165, len(t))
    hz = compute_hr_zones(list(zip(t.tolist(), bpm.tolist())))
    assert hz["n_samples"] == 60 and hz["max_bpm"] == pytest.approx(165.0)
    st = set_hr_stats(t, bpm, 10.0, 40.0)
    assert st is not None and st["peak_bpm"] > st["start_bpm"]


# ------------------------------------------------------------------ 4. catalog >= 225
def test_catalog_coverage_and_resolution():
    from vbt.catalog import load_catalog, resolve_exercise, search_exercises, CANONICAL_MUSCLES, RADAR_AXES
    cat = load_catalog()
    assert len(cat) >= 225
    assert len({e["id"] for e in cat}) == len(cat)
    for e in cat:
        assert e["primary_muscles"] and set(e["primary_muscles"]) <= set(CANONICAL_MUSCLES)
        assert set(e["secondary_muscles"]) <= set(CANONICAL_MUSCLES)
        assert e["radar_axis"] in RADAR_AXES
    for name in (
        "Bench Press (Barbell)", "Deadlift (Barbell)", "Squat (Barbell)",
        "Bulgarian Split Squat (Dumbbell)", "Lat Pulldown (Cable)",
        "Pulldown (Wide Parellel Grip)", "Triceps Pushdown", "Triceps Rope Pushdown",
        "Hammer Curl (Dumbbell)", "Lateral Raise (Dumbbell)", "Lying Leg Curl (Machine)",
    ):
        r = resolve_exercise(name)
        assert r["primary_muscles"]
    assert search_exercises(query="bench", equipment="barbell")


# ------------------------------------------------------------------ 5. recovery, radar, SVG, overrides
def test_recovery_radar_svg_and_override(tmp_path):
    from vbt.recovery import compute_recovery, set_override, muscle_balance_radar, body_map_svg, CANONICAL_MUSCLES
    ov = tmp_path / "overrides.json"
    rec = compute_recovery(overrides_path=ov, as_of="2026-11-30T10:00:00+00:00")
    assert rec["n_workouts_analyzed"] >= 4
    assert 0 <= rec["overall_readiness_pct"] <= 100
    assert rec["muscles"]["quads"]["readiness_pct"] < 100.0
    set_override("quads", 42.0, overrides_path=ov, note="sore")
    rec2 = compute_recovery(overrides_path=ov, as_of=None)
    assert rec2["muscles"]["quads"]["override_active"] is True
    assert rec2["muscles"]["quads"]["readiness_pct"] == pytest.approx(42.0, abs=1.0)
    for metric in ("sets", "volume", "effective_reps"):
        rad = muscle_balance_radar(days=90, metric=metric)
        assert len(rad["axes"]) == 6
    svg = body_map_svg(rec)
    for m in CANONICAL_MUSCLES:
        assert f'data-muscle="{m}"' in svg


# ------------------------------------------------------------------ 6. planner & plates
def test_planner_and_plate_calculator():
    from vbt.planner import progressive_overload, personal_records, generate_workout, plate_calculator
    prs = personal_records()
    assert prs["total_workouts"] >= 4 and prs["all_time_volume_kg"] > 10000
    po = progressive_overload("Bench Press (Barbell)")
    assert po["action"] in ("increase_load", "add_rep", "hold", "deload")
    wk = generate_workout(split="auto", n_exercises=6)
    assert len(wk["exercises"]) == 6
    kg = plate_calculator(100.0, bar_kg=20.0, unit="kg")
    assert kg["achievable_kg"] == 100.0 and sum(kg["per_side"]) == 40.0
    lb = plate_calculator(100.0, bar_kg=20.0, unit="lb")
    assert lb["unit"] == "lb" and lb["per_side"]


# ------------------------------------------------------------------ 7. Motra XLSX portability
def test_motra_xlsx_import_and_exports(tmp_path):
    from vbt.portability import read_xlsx_rows, import_workouts_file, export_workouts, save_imported_workouts
    raw = _make_motra_xlsx_bytes()
    xlsx = tmp_path / "Motra_Workouts_Export.xlsx"
    xlsx.write_bytes(raw)
    rows = read_xlsx_rows(xlsx)
    assert rows[0][0] == "Full Body Motra"
    imp = import_workouts_file(xlsx)
    assert imp["summary"]["n_workouts"] == 1 and imp["summary"]["n_sets"] == 3
    w = imp["workouts"][0]
    assert w["title"] == "Full Body Motra" and w["avg_hr"] == 134.0
    assert w["hr_zones"]["zone_2"] == 1400
    hist = tmp_path / "imported_workouts.json"
    s1 = save_imported_workouts(imp["workouts"], history_path=hist)
    s2 = save_imported_workouts(imp["workouts"], history_path=hist)
    assert s1["added"] == 1 and s2["added"] == 0  # idempotent dedup
    for fmt in ("strong-csv", "hevy-csv", "json", "markdown"):
        out = export_workouts(imp["workouts"], fmt=fmt)
        assert "Bench Press (Barbell)" in out
    # Strong CSV roundtrip
    csv_path = tmp_path / "out.csv"
    csv_path.write_text(export_workouts(imp["workouts"], "strong-csv"))
    rt = import_workouts_file(csv_path)
    assert rt["summary"]["n_sets"] == 3


# ------------------------------------------------------------------ 8. HR ingest roundtrip
def test_ingest_preserves_heart_rate(tmp_path):
    import pandas as pd
    from vbt.ingest import ingest
    data, _ = synth_set(n_reps=5, seed=2)
    G = 9.80665
    t = data["t"] + 1.0
    wm = pd.DataFrame({"seconds_elapsed": t, "rotationRateX": 0.0, "rotationRateY": 0.0, "rotationRateZ": 0.0,
                       "gravityX": data["grav"][:, 0] / G, "gravityY": data["grav"][:, 1] / G, "gravityZ": data["grav"][:, 2] / G,
                       "accelerationX": data["acc"][:, 0] / G, "accelerationY": data["acc"][:, 1] / G, "accelerationZ": data["acc"][:, 2] / G})
    hr = pd.DataFrame({"seconds_elapsed": np.linspace(t[0], t[-1], 20), "bpm": np.linspace(110, 155, 20)})
    z = tmp_path / "rec.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("WristMotion.csv", wm.to_csv(index=False))
        f.writestr("HeartRate.csv", hr.to_csv(index=False))
        f.writestr("Metadata.csv", "device name,recording timezone,recording epoch time\nApple Watch,Europe/Stockholm,1793525820000\n")
    d = ingest(z, "Workout\nBench Press\n60kg x 5\n", root=tmp_path / "sessions", session_id="test-hr")
    assert (d / "heart_rate.csv.gz").exists()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["hr"]["max_bpm"] == pytest.approx(155.0, abs=0.5)


# ------------------------------------------------------------------ 9. MCP server
def test_mcp_server_protocol():
    from vbt.mcp_server import MCPServer
    srv = MCPServer()
    init = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
    tools = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    assert len(tools) == 12
    resources = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})["result"]["resources"]
    assert len(resources) == 4
    call = srv.handle_message({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "calculate_plates", "arguments": {"target_kg": 100.0}}})
    assert not call["result"].get("isError")
    for uri in ("vbt://recovery/current", "vbt://sessions/index", "vbt://learning/scoreboard", "vbt://catalog/exercises"):
        rr = srv.handle_message({"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": uri}})
        assert "error" not in rr and rr["result"]["contents"][0]["text"]


# ------------------------------------------------------------------ 10. Watch bundle, dashboard & Apple scaffold
def test_watch_bundle_dashboard_and_apple_scaffold(tmp_path):
    from vbt.watch_sync import export_profile_bundle
    from vbt.dashboard import build as build_dashboard
    bundle = export_profile_bundle(out=tmp_path / "profile_bundle.json")
    assert bundle["schema_version"] == "1.0"
    assert len(bundle["catalog_compact"]) >= 225
    assert (tmp_path / "profile_bundle.json").exists()
    dp = build_dashboard(path=tmp_path / "dashboard.html")
    assert dp.exists() and dp.stat().st_size > 10000

    required_apple = [
        "apple/project.yml",
        "apple/Config/LocalSigning.xcconfig.example",
        "apple/README.md",
        "apple/Packages/LiftTelemetryKit/Package.swift",
        "apple/Packages/LiftTelemetryKit/Sources/LiftTelemetryKit/Models.swift",
        "apple/Packages/LiftTelemetryKit/Sources/LiftTelemetryKit/VBTSignalEngine.swift",
        "apple/Packages/LiftTelemetryKit/Sources/LiftTelemetryKit/SessionExportWriter.swift",
        "apple/LiftTelemetryWatch/LiftTelemetryWatchApp.swift",
        "apple/LiftTelemetryWatch/WatchWorkoutManager.swift",
        "apple/LiftTelemetryWatch/WatchActionButtonIntents.swift",
        "apple/LiftTelemetryWatch/WatchActiveWorkoutView.swift",
        "apple/LiftTelemetryIOS/LiftTelemetryIOSApp.swift",
        "apple/LiftTelemetryIOS/WatchConnectivityBridge.swift",
        "apple/LiftTelemetryIOS/DashboardView.swift",
        "apple/LiftTelemetryIOS/RecoveryBodyMapView.swift",
        "apple/LiftTelemetryIOS/ActiveWorkoutView.swift",
        "apple/LiftTelemetryIOS/SyncExportView.swift",
    ]
    for rel in required_apple:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 100, f"missing/empty: {rel}"
        if rel.endswith(".swift"):
            txt = p.read_text()
            assert txt.count("{") == txt.count("}"), f"unbalanced braces in {rel}"
            assert "TODO" not in txt, f"TODO found in {rel}"


# ------------------------------------------------------------------ 11. FastAPI Studio endpoints
def test_fastapi_app_routes():
    pytest.importorskip("fastapi")
    from vbt.app import app
    routes = {r.path for r in app.routes if hasattr(r, "path")}
    for expected in ("/", "/api/overview", "/api/sessions", "/api/recovery", "/api/radar", "/api/prs", "/api/plates", "/api/catalog", "/api/learning", "/api/watch/profile-bundle", "/mcp"):
        assert expected in routes
    try:
        from fastapi.testclient import TestClient
    except Exception:
        pytest.skip("httpx not installed for TestClient")
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/overview").status_code == 200
    assert client.get("/api/catalog?q=bench").status_code == 200
    assert client.get("/api/plates?target_kg=100").status_code == 200
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).json()["result"] == {}
