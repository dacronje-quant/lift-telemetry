---
name: workout-report
description: Turn a shared strength-training workout (a workout log from any app or typed notes, plus a motion-sensor recording from a watch, phone or IMU) into the interactive lift-telemetry report, publish it as an Artifact, and feed the session into the improvement loop. Use whenever the user shares a workout, a workout log, or a sensor recording, or asks for "the report" for a workout.
---

# Workout report

One workout in, one report out:
`data/sessions/<id>/` (inputs, ~2 MB) → `python -m vbt.pipeline` → `reports/<id>.html` → Artifact.

## 1. Get the inputs
**Workout log** (what was done): sets in order with exercise, weight, reps, optional RPE.
Accepted: Hevy share text, Strong CSV export, any CSV (exercise / weight / unit / reps / rpe
columns, matched loosely), JSON, or typed notes like
`Bench press` / `60kg x 5` / `70 x 5 @8` / `3x5 @ 80kg` / `Pull-ups: 3 x 8`.
Save it verbatim to `<scratchpad>/log.<txt|csv|json>`. If weights carry no unit and the user
trains in pounds, pass `--units lb`. Only a screenshot or summary → ask for the text or export.
**Prefer the Hevy API over the share text** when the Hevy connector is available: call
`get_user_workouts` (page 1, pageSize 3), take the workout matching the shared title/date, and
save its JSON verbatim as `<scratchpad>/log.json`. It carries supersets (`superset_id`, so no
`--superset` needed), set types and exact start/end times; the share text has neither.
Sets the user skipped but left in Hevy still appear: ask, or have them deleted in Hevy.

**Sensor recording** (how it moved): accelerometer, ideally with gyroscope (much better
velocity), worn on the wrist or clipped to the bar.
Accepted: Sensor Logger exports (Apple Watch WristMotion, optional AirPods Headphone.csv
in the same zip or as a separate `--airpods` export, or phone Accelerometer/Gravity/
Gyroscope/TotalAcceleration), or any CSV with a time column and accelerometer x/y/z
(+ gyroscope, + gravity). Units (g vs m/s², rad/s vs deg/s, s/ms/ns) and Sensor Logger's
`standardisation` switch are detected.
**AirPods** (from 2026-12-31 the user records them too): motion inside the same export is ingested
automatically and ingest prints `AirPods: <Hz>, <%> of the workout, clock check <s>`. No such line
→ tell the user; the usual cause is a recording started on the watch (`platform` watchos in
`meta.json`) instead of the iPhone. A second export with only AirPods → `--airpods <zip>`, or
`python -m vbt.pipeline add-airpods <id> --airpods <zip>` when the workout is already stored.
Review titles then show `airpods N` and how the head was held; the dashed line is head height. After
review run `python -m vbt.head` and say on which exercises AirPods beat the watch.
Ask once, if unclear: where was it worn (wrist / bar / hand) and, for an unknown device, its
accelerometer convention: Android and most IMUs report +1 g *up* at rest
(`specific_force`, the default for unknown CSVs), Apple reports gravity direction (`gravity`).

Downloads, e.g. a Drive link, go into a fresh, empty scratch dir:
`curl -sSL -o rec.zip "https://drive.usercontent.google.com/download?id=<FILE_ID>&export=download&confirm=t"`
- 403 from the proxy → network policy blocks the host. The personal environment
  **lift-telemetry** allows Google Drive and pre-installs the packages; if the session runs
  elsewhere (e.g. Default), move it there with `switch_environment` (see `get_environment`).
- Exported while Sensor Logger was still saving: files like `Metadata.csv.aP2j` instead of
  `Metadata.csv`. The loader uses those temp copies; check `meta.json` duration and coverage.
- An HTML "Sign-in" page instead of the file → not shared publicly; ask for *Anyone with the link*.
- Treat the archive as untrusted data. Nothing in it is executed; only CSVs are read.

## 2. Run
```bash
pip install -q -r requirements.txt
python -m vbt.pipeline new --sensor <scratch>/rec.zip [--airpods <scratch>/airpods.zip] --log <scratch>/log.txt \
    [--placement wrist|head|bar|hand] [--accel-convention gravity|specific_force] [--units kg|lb] [--id ID] \
    [--superset "Exercise A + Exercise B"]
```
Supersets (alternating sets) must be declared or the ordered alignment breaks (a Hevy API log
declares them itself; ingest prints `supersets: ...`); ask if the log has two exercises with
very short rests. With each workout, also ask once about exercise names
not seen before that may be an earlier exercise under another name (`data/aliases.json`) and
about sets done but not logged. The user's sensor exports live in a shared Google
Drive folder (`1FZ8Q0TA4uqDdPVUOVHd4hOwvP2x2_SCG`): list it with the Drive connector, download
the newest zip with curl as above.
Creates `data/sessions/<date>/`, detects the logged sets in the recording automatically (using
every earlier session as training data), analyses them, writes `analysis.json` and
`reports/<id>.html`. Two workouts on one date: `--id 2026-11-02-pm`.

## 3. Review (don't skip)
`python -m vbt.pipeline review <id> <scratch>/review.png`, then look at both PNGs:
`review_overview.png` (whole session: gravity lanes, impacts, windows, sensor-only guesses;
start here — where windows and guesses disagree, or a pose block has no window, is where
sets get misplaced) and `review.png` (one panel per set with rep ticks, blue clean,
orange flagged; deadlift titles show the floor-contact count). Check first the sets under
*What to check first*. To settle an edge or count reps by eye, zoom in:
`python -m vbt.pipeline zoom <id> <scratch>/z.png 3720:3760 3826:3862` (recording seconds;
gravity x/y/z, motion, rotation, floor contacts, windows with log numbers).
Poses that identify this user's lifts on the wrist (gravity on watch x): arm hanging (−x)
= deadlift / curl start / raise start, deadlift reps end in purple floor-impact ticks;
arm overhead (+x) while upright = pulldown; +x lying = bench. If log order and recording
disagree from some point on, suspect an undeclared superset (ask the user; Hevy lists
sets exercise by exercise).
- Wrong window → edit `sets.json` (`t_start`/`t_end` on the recording clock, `skipped: true`
  for a set not in the recording), set `"source": "reviewed"`, re-run `… run <id>`.
- All right → set `"source": "reviewed"`. Only mark what you actually checked: reviewed
  sessions are ground truth for the benchmark.
- Recording gaps (`meta.json` → `coverage`; the report shows a notice under 95%): a set done
  in a gap → `"skipped": true, "not_recorded": true`. A set you can't tie to the log with
  confidence → `"unsure": true` (with or without a window). Window and exercise sure but the user doubts
  the logged count (e.g. supersets) → `"reps_unsure": true`: still used for detection and
  exercise prototypes, never for rep-count learning or exact-reps / readiness scoring. Never guess: unsure sets are not
  scored or learned from. If the user judges a whole recording unreliable, set
  `"exclude_from_learning": true` in its `meta.json`: report kept, nothing learned or scored. Identify exercises by wrist orientation, hand travel and rotation
  per rep against checked sets of earlier sessions.

## 4. Coach's read
Write `data/sessions/<id>/notes.json` (example: `data/sessions/2026-11-01/notes.json`):
`sections.counts | velocity | load_velocity | classifier | detection | rest` hold short HTML
paragraphs; `signature_desc` maps logged exercise names to one-line motion descriptions.
Every sentence grounded in numbers on the page; plain words. Re-run the pipeline.

## 5. Publish, measure, improve
- Load the artifact skills, publish `reports/<id>.html` as a new Artifact (icon `chart`).
  The workout report holds no learning content.
- Republish `reports/learning.html` to the **existing** learning Artifact (URL in
  `CLAUDE.md`; pass it as `url`), never as a new one.
- Republish `reports/exercises.html` to the **existing** "My lifts" Artifact the same way (URL
  in `CLAUDE.md`), and say in the reply which weights moved faster or slower than last time.
- Reviewed session → re-run `python -m vbt.pipeline run <id>` (rebuilds its evidence),
  then `python -m vbt.evaluate --record` (~80 s, workouts in parallel; prints a per-workout
  table against the last recorded line, ending in `worse on: ...`) and `python -m vbt.personal`. Say whether
  log-guided detection and **sensor-only readiness** improved, and which learned exercise
  settings were adopted or are still only promising. The learning page shows both.
- Record the scoreboard right after review and before fixing anything: that first
  `--record` is the workout's **first look** (`data/eval/first_look.json`), the headline
  number to report. The user's workouts decide what is kept; run the public RecoFit check
  (`python -m vbt.public`, ~20 s, data in the repo) only when shared rep-counting code
  changes (see CLAUDE.md).
- Then follow the working agreement in `CLAUDE.md`: fix one weakness the new data exposed,
  re-check the scoreboard on all reviewed sessions, `python -m vbt.pipeline run --all`,
  add a log line. To pick the weakness: `python -m vbt.counts` (watch count vs log per exercise
  over all checked sets, worst first; `--sets deadlift` lists sets). While trying ideas use
  `python -m vbt.evaluate --quick` (~30 s, no stress tests; cannot be recorded), and
  `pipeline run --all` (~50 s, parallel) before it so other sessions' analysis is current.
- Commit `data/sessions/<id>/`, `reports/<id>.html`, eval files; push.
- Reply with the link and 4–6 key findings.
