# lift-telemetry

Turn motion-sensor recordings and any gym workout log into per-workout reports on reps, bar
speed and fatigue, improving with every session.

* **Sensors**: Apple Watch or phone via Sensor Logger, or any IMU CSV (accelerometer, ideally with
  gyroscope), worn on the wrist or clipped to the bar. Units and conventions are detected; gravity is
  estimated when the device doesn't provide it (`vbt/sensors.py`).
* **Workout logs**: Hevy share text, Strong CSV, any CSV, JSON or typed notes (`vbt/logs.py`).

A clean-room build from published velocity-based-training (VBT) methods.

## Recording
Anything that logs a 3-axis accelerometer at ≥ 25 Hz works; a gyroscope makes velocities much
more accurate. Supported setups (Apple Watch is validated on a real session; the generic IMU path
on that watch's raw accelerometer and on synthetic data; the phone path is not yet tested on a real
recording):
* **Apple Watch + Sensor Logger** (free): enable *Wrist Motion* (100 Hz) + *Heart Rate* (keeps the
  watch active in the background), export CSV/zip.
* **Phone + Sensor Logger** (iOS/Android): Accelerometer, Gravity, Gyroscope. Strap it to the
  forearm or clip it to the bar.
* **AirPods next to the watch** (second sensor; first used 2026-12-31): start the recording **on the
  iPhone**, not on the watch, with *Headphone Motion*, *Wrist Motion* and *Heart Rate* on, and keep the
  phone nearby. Leave *Standardise Units & Frames* off. AirPods motion in the export is picked up by
  itself. Recorded separately: `--airpods airpods.zip` with `pipeline new`, or
  `python -m vbt.pipeline add-airpods <id> --airpods airpods.zip` for a stored workout (the clocks are
  lined up from the timestamps). They show how the head was held (lying, upright, hinging) and moved, which
  helps tell lifts apart (`vbt/head_motion.py`), and count lifts where the body moves a second time
  (`vbt/head.py`). The watch's count is kept until AirPods beat it on two checked workouts
  (`python -m vbt.head`); pull-ups and dips, where the wrist stays still, are counted from AirPods.
* **AirPods alone**: `--placement head`. Only lifts where the body moves can be counted.
* **Any IMU / other app**: a CSV with a time column and acc x/y/z (+ gyro x/y/z). Pass
  `--accel-convention gravity` if the device reads −1 g on the axis pointing up at rest (Apple),
  otherwise the default `specific_force` (+1 g up; Android and most IMUs) applies.

Wear it snug and in the same place every session. Wrist ≈ bar path for squat / bench / OHP /
deadlift; `--placement bar` for a bar-mounted sensor.

## Single set (quick look)

```bash
pip install -r requirements.txt
python -m vbt WristMotion.csv --plot set.png
```
Output: rep count; mean concentric, peak velocity and ROM for each rep; velocity loss across the set.

1RM from several sets:
```python
from vbt import estimate_1rm
estimate_1rm([60, 80, 100], [0.95, 0.72, 0.50], lift="squat")
```

## How it works
1. Vertical accel = user acceleration projected onto −gravity (CoreMotion gives both).
2. Band-passed double integration → drift-free position → peaks/valleys = reps.
3. For each rep: integrate accel top→top with zero-velocity resets at both ends
   (stationary) + linear de-drift; the concentric phase is the positive-velocity lobe.
4. Load–velocity linear fit → e1RM at minimum velocity threshold.

## Whole-workout recording (no per-set exports)
Start one Sensor Logger recording at the start of the session and stop it at the end.
```bash
python -m vbt WristMotion.csv --session
```
Sets are split on rest periods of 20 s or more (`split_sets` in `vbt/session.py`; tune `min_rest_s`,
`active_thresh`). Walking between stations can show up as a false "set". Most of
those have no reps and get dropped.

## One workout → one report
```bash
python -m vbt.pipeline new --sensor recording.zip --log workout.txt     # ingest + detect + analyse + HTML (auto-detects Headphone.csv inside zip)
python -m vbt.pipeline new --sensor watch.zip --airpods airpods.zip --log workout.txt  # separate Watch + AirPods exports
python -m vbt.pipeline add-airpods 2026-12-31 --airpods airpods.zip # attach AirPods to an existing session
python -m vbt.pipeline review 2026-11-01 review.png                    # rep-marker grid for a quick check
python -m vbt.pipeline run --all                                       # re-run everything after a code change
python -m vbt.evaluate --record                                        # benchmark vs human-checked sessions
```
* `data/sessions/<id>/`: `log.json` + `log_source.*` (normalised and original log), `sensor_25hz.csv.gz`
  (canonical 25 Hz wrist motion table), optional `head_25hz.csv.gz` (25 Hz AirPods head motion on the same clock),
  `meta.json`, `sets.json` (set windows: `auto` or human `reviewed`/`manual`), `notes.json`
  (optional commentary), `analysis.json` (compact results that feed the cross-session library).
* `reports/<id>.html`: the interactive report.
* `vbt/align.py`: finds the logged sets in the recording, guided by the workout log (rep counts, rhythm,
  wrist orientation and ROM consistency, rest gaps, plus an exercise model trained on earlier sessions).
  No hand marking needed.
* `vbt/workout.py`: per-exercise rep segmentation, per-rep velocity/ROM/tempo, plausibility flags,
  features, classifier. `vbt/library.py`: cross-session data. `vbt/evaluate.py`: scoreboard.
* `vbt/personal.py`: learns how *you* do each exercise from checked workouts (`python -m vbt.personal`).
  `vbt/infer.py`: sensor-only mode, run on every workout as a shadow test with the log hidden
  (`python -m vbt.infer <id>`); its "readiness" score tracks progress toward log-free use.
* `reports/exercises.html` (`python -m vbt.exercises`): one view per exercise: speed at the same
  weight over time, recent reps by weight and speed, rep shape, totals, muscles.
* `reports/learning.html` (`python -m vbt.learning`): the learning page, separate from the workout
  reports: readiness over time, per-workout shadow tests, learned exercise settings, scoreboard.
* Workflow for new workouts: `.claude/skills/workout-report/SKILL.md`. Improvement loop: `docs/IMPROVING.md`.

## Ultimate Platform (Local-First, Open, No Subscription)

Everything runs 100% locally — no account, no cloud lock-in, no subscription:

* **Interactive Local Web Studio** (`vbt/app.py`, `vbt/static/index.html`):
  ```bash
  python -m vbt.app --port 8765
  ```
  5-tab UI: Dashboard & clickable Anatomical Muscle Recovery Body Map + 6-Axis Balance Radar + Smart Workout Generator, Sessions & Visual Set Window Editor (+ 1-click "Map Once" calibration), Drag-and-Drop Ingest & Motra Converter, AI Learning Lab, and 231-Exercise Catalog / Visual Plate Calculator / Watch & MCP Sync.
* **Standalone Training Dashboard** (`vbt/dashboard.py`):
  ```bash
  python -m vbt.dashboard    # -> reports/dashboard.html
  ```
  Single self-contained HTML page with recovery body map, 6-axis radar, PRs, progressive overload cards, smart workout preview, and links to every session report + `learning.html`.
* **Local MCP Server for Claude, ChatGPT & AI Agents** (`vbt/mcp_server.py`):
  ```bash
  python -m vbt.mcp_server                         # stdio JSON-RPC 2.0
  python -m vbt.mcp_server --http --port 8766      # standalone Streamable HTTP (also mounted at /mcp in vbt.app)
  ```
  Exposes **12 tools** (`list_sessions`, `get_workout_telemetry`, `get_muscle_recovery`, `set_muscle_override`, `get_muscle_balance`, `get_exercise_progression`, `generate_smart_workout`, `calculate_plates`, `get_personal_learning_status`, `run_sensor_only_inference`, `search_exercise_catalog`, `convert_motra_export`) and **4 `vbt://` resources**.
* **Universal Motra (`.xlsx` / `.csv`), Hevy & Strong Importer / Exporter** (`vbt/portability.py`):
  Pure Python stdlib `.xlsx` parser (zero `openpyxl` dependency). Import Motra's official multi-workout block `.xlsx` / `.csv` (including HR zones, effort, rest, notes) and export losslessly to `strong-csv` (Hevy "Import Strong CSV" compatible), `hevy-csv`, `json`, or `markdown`. You can also pass a Motra `.xlsx` directly as `--log` to `python -m vbt.pipeline new`.
  ```bash
  python -m vbt.portability convert Motra_Workouts_Export.xlsx --to strong-csv -o hevy_import.csv
  python -m vbt.portability import Motra_Workouts_Export.xlsx
  ```
* **1-Set "Map Once" Custom Exercise Calibration** (`vbt/calibrate.py`):
  Searches `pos`, `gx`, `gy`, `gz`, and `pca1` (1st principal component of 6-axis `[acc, gyro]`) to lock onto any custom exercise from a single counted set, saving DTW shape templates in `data/calibrated_exercises.json`.
  ```bash
  python -m vbt.calibrate add <session_id> <start_s> <end_s> "My Exercise" <reps> --muscles chest,triceps
  python -m vbt.calibrate list
  ```
* **VBT Failure Score (0–100), Form-Slip Detection & Heart Rate Fusion** (`vbt/fatigue.py`):
  Per-set velocity loss, concentric grind, ROM fatigue, and optional HR surge combined into a 0–100 failure score, estimated RIR/RPE, effective reps, and rep-indexed form-slip warnings. `HeartRate.csv` from Sensor Logger is preserved as `heart_rate.csv.gz` with 5-zone HR summaries in `meta.json`.
* **231-Exercise Anatomy Catalog, VBT-Weighted Recovery & Smart Planner** (`vbt/catalog.py`, `vbt/recovery.py`, `vbt/planner.py`):
  16 canonical muscle groups, muscle-size-specific recovery half-lives weighted by actual VBT proximity-to-failure (with manual overrides), 6-axis balance radar (`sets` / `volume` / `effective_reps`), Front + Back anatomical SVG body map, VBT-aware progressive overload, Speed PRs, smart workout generator, and kg/lb barbell plate calculator.
* **Native SwiftUI iPhone & Apple Watch App Scaffold** (`apple/`, `vbt/watch_sync.py`):
  Export your learned prototypes, profiles, catalog, and recovery snapshot directly to the Watch app:
  ```bash
  python -m vbt.watch_sync export -o profile_bundle.json
  ```
  See `apple/README.md` for Xcode 16 + XcodeGen setup (Watch Ultra Action Button, 100 Hz streaming VBT engine, live failure score ring, Digital Crown confirm, 1-set "Map Once", and direct `WristMotion.csv` / `HeartRate.csv` / `log.json` export back to `lift-telemetry`).

