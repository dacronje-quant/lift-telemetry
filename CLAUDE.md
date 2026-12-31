# lift-telemetry (Python package: vbt)

Strength-training telemetry: any motion-sensor recording (watch, phone, IMU; wrist or bar)
plus any workout log (Hevy, Strong, CSV, typed notes, JSON) becomes `data/sessions/<id>/`
and an interactive report on sets, reps, velocity and fatigue.
Inputs are normalised by `vbt/logs.py` (logs) and `vbt/sensors.py` (sensors); everything
downstream is source-agnostic.

- **When the user shares a workout, follow `.claude/skills/workout-report/SKILL.md`.**
- Algorithm changes: **the user's own workouts decide** (goal: accurate for this user first).
  Measure with `python -m vbt.evaluate` (~80 s, parallel; prints the change per workout vs the
  last recorded line and `worse on: ...`; `--quick` ~30 s for trials, not recordable);
  keep a change only if no reviewed workout gets worse, and record it after committing
  (`--record`). Refresh reports with `python -m vbt.pipeline run --all` (~50 s, parallel).
  Find weak spots with `python -m vbt.counts` (watch count vs log per exercise).
- Public check (RecoFit: many people, true rep counts) is an overfitting alarm, not a veto.
  Run `python -m vbt.public [--record]` (~20 s) only when the shared
  rep-counting code changes: `find_turnarounds`, `position` and the filters, or the generic
  path of `analyze_set` (ghost rules, edge extension, plausibility flags). Skip it for
  exercise-specific profiles, recognition, alignment, personal learning, scoring and
  reports (it cannot move; 5 of 5 recorded runs were identical). A RecoFit drop means look
  closer, not reject: keep a change that helps on >= 2 of the user's workouts even if
  RecoFit drops a little, and write the trade-off in the log. Data: the 114 sets it uses,
  committed as `data/public/recofit_subset.pkl.xz` (9.1 MB, CDLA-P-2.0, attribution in
  `data/public/README.md`); `--data <dir> --rebuild-cache` rebuilds it from the 1.56 GB file.
- Headline accuracy is the **first look**: each workout's sensor-only score the first time
  it is recorded, before any fix is tuned on it (`data/eval/first_look.json`, written by
  `evaluate --record`). So always record right after review, before fixing anything.
- Tests: `python -m pytest -q tests` (fast, synthetic data only).
- Cloud environment: **lift-telemetry** (personal) allows Google Drive downloads and
  pre-installs requirements.txt; Default blocks Drive.
- Logs: prefer the Hevy API JSON (Hevy connector, `get_user_workouts`) over share text:
  supersets and exact times come with it.
- Never commit raw sensor exports; the 25 Hz `sensor_25hz.csv.gz` (and optional `head_25hz.csv.gz` for AirPods) is the stored copy.
- **AirPods** (optional second sensor, `head_25hz.csv.gz`, loaded as `data["head"]`): `vbt/head_motion.py` holds the
  physics (posture, head travel, coupling to the wrist) that help place and name sets; `vbt/head.py` holds the
  counts and the rule that AirPods must earn them. Head shapes in the fingerprints and learned head
  features wait for 2 checked workouts with AirPods. Without AirPods nothing changes.
- `sets.json` `source`: `auto` (detector), `reviewed`/`manual` (human-checked ground truth).
  Only mark windows reviewed after actually checking them.

## Goal
One day the user hands over **sensor data only** and gets the whole workout back (sets,
exercises, reps, velocity), tailored to how *they* lift. Every logged workout is training
data toward that. Three mechanisms carry it:
- `vbt/personal.py` learns per exercise, from checked sets: which rep signal and rest point
  count the user's reps best, whether setup/unrack cycles should count, a motion prototype,
  and personal tempo / range-of-motion / rotation norms. A learned setting replaces the
  generic one only with evidence from >= 2 workouts that also wins on held-out sets.
  `python -m vbt.personal` prints the current state.
- `vbt/fingerprint.py` is the exercise database: `data/fingerprints.json` (~29 KB) holds the
  average rep of every checked set (16 steps x 7 channels, int8) and is refreshed automatically
  by the pipeline and evaluate. It names sets, finds them in sensor-only mode and removes
  unrack / re-rack cycles. `python -m vbt.fingerprint check` prints its accuracy, `match <sid>
  <start> <end>` names a window.
- `vbt/infer.py` is the sensor-only mode. The pipeline and `vbt.evaluate` run it as a
  *shadow test*: log hidden, knowledge from other workouts only, scored against the log.
  "Readiness" = share of logged sets found, named and counted exactly. That number is the
  project's north star; report it after every workout.
- **Learning is kept out of the workout reports.** `reports/<id>.html` is about that
  workout only. Everything about the system learning (readiness trend, per-workout shadow
  tests, learned per-exercise settings, scoreboard history) lives on one page,
  `reports/learning.html` (`python -m vbt.learning`; the pipeline rebuilds it), published
  as a single Artifact that is updated in place after every workout:
  https://claude.ai/artifact/L6TKF62UyjYP97cihDmz83
- **Exercise pages** (`reports/exercises.html`, `python -m vbt.exercises`; the pipeline rebuilds
  it): one view per exercise with speed at the same weight over time, every recent rep, rep
  shape, totals and muscles. Update this Artifact in place after every workout too:
  https://claude.ai/artifact/3LzxFZoZK1YABCrBZFLags

## Working agreement (ongoing project)
This is a living project: the user sends a new workout (workout log + sensor recording)
after every session, and each one should leave the system better than before.
For every new workout:
1. Produce and publish its report (skill above) and commit the session.
2. Review its set windows and mark them `reviewed`, so it becomes ground truth.
3. Run `python -m vbt.evaluate --record` and compare with the previous line in
   `data/eval/history.jsonl`. Say in the reply whether log-guided detection and the
   sensor-only readiness got better or worse, and what `python -m vbt.personal` now
   adopts or still considers promising.
4. Fix at least one weakness the new data exposed (new exercise profile, a missed set,
   a miscounted rep pattern, a new log or sensor format, a template issue) or take one item
   from `docs/IMPROVING.md`,
   keeping it only if the scoreboard holds on all reviewed sessions. Then
   `python -m vbt.pipeline run --all` so older reports pick up the improvement.
5. Add a dated line to the log below: what was learned and what changed.

## Log
- 2026-11-01: first session (Full Body C, 22 sets / 7 exercises). Built the pipeline,
  log-guided set detection (22/22 on this session), cross-session library and eval harness.
  Weak spots: sets done but not logged (18/21 placed), invisible exercises placed on
  noise. Exercise model across sessions needs a second workout.
- 2026-11-05: learning loop. Attitude quaternion now stored. vbt/personal.py (evidence per
  checked session, held-out-gated adoption) and vbt/infer.py (sensor-only mode + shadow test).
  Nov 1 baseline, same-day only: 21/22 sets found, 16 named, 9 exact reps, 1 false set ->
  readiness 36%. One-day tuning of rep signals overfits (held-out error 0.64 vs generic 0.45),
  so nothing is adopted until a second checked workout. Candidates to confirm next time:
  pulldown and split squat counted from rotation y. Set-vs-noise thresholds in infer.py are
  provisional (tuned on Nov 1).
- 2026-11-06: rep-shape features (time-normalised height, rotation pattern, rotation rate per
  rep) added to exercise recognition. Nov 1, each set hidden: 20 -> 21/22 named; sensor-only:
  16 -> 17 named, readiness unchanged at 36% (8/22). Rhythm features (concentric share) hurt
  (19/22) and were dropped. Also fixed sensor-only choosing a hypothesis that then failed the
  set-vs-noise check (now only hypotheses that pass compete). Bottleneck is rep counting:
  edge cycles and -1 undercounts. Next: learned edge-cycle rejection (needs 2+ checked workouts).
- 2026-11-07: second workout (Full Body A, 26 sets). The watch paused 16x and stopped
  motion at 40 min: 61% recorded. Resampling had bridged gaps with invented motion -> gaps now
  marked (`valid`, `meta.coverage`), motion zeroed, report notice. Pushdown+curl superset
  (user) -> `--superset`, sets interleaved. Partial review (`unsure`, `not_recorded`): only 1
  set fully checked (pushdown 9), 2 curls identified but counts unconfirmed, 1 not recorded,
  22 unsure. Exercise names now grouped across apps/days (`same_exercise`): pushdown is the
  first exercise with 2 workouts of evidence; its learned signal lost on held-out sets, so
  generic stays. Detection prior learns from checked sessions only. First cross-day
  sensor-only test: 1/1 checkable set found and named, reps off by 1 (readiness 0/1).
  Also: "reps @ weight" logs, day-first dates, workout-name extraction.
  Later the same day the user confirmed the renamed exercises are the same
  (`data/aliases.json`), then chose to EXCLUDE Nov 7 from learning and scoring (unreliable
  recording): `meta.json` "exclude_from_learning" (vbt.io.is_excluded). Report and data kept;
  the code fixes stay. Ground truth is Nov 1 only again.
- 2026-11-06 (later): public benchmark added (vbt/public.py, RecoFit dataset, CDLA-P-2.0).
  It exposed a systematic -1 rep undercount: a first rep out of the unrack or a slower last
  rep broke the chain's regularity test and was dropped. Fix: extend the rep chain by one
  turnaround at each end with looser rules + reflect-pad edges (only when the window is known;
  off in sensor-only mode, where it picked up setup motion: readiness 36 -> 27%). Public: reps
  exact 13 -> 29%, within +-1 68 -> 76% (RecoFit published 93%), mean error -1.15 -> -0.40;
  recognition across people 72 -> 77% with rep shape. Nov 1 log-guided: consistent sets
  13 -> 16/22. Also: whole-word exercise matching ("row ... on bench" is a row), plural
  names, gravity check no longer rejects explosive moves. Tried and rejected: peeling
  "unusual" edge reps by shape/ROM/tempo (edge reps are real; their kinematics are just
  poorly estimated) - every variant cut exact counts.
- 2026-11-01 (later): made inputs generic. vbt/logs.py (Hevy, Strong, CSV, notes, JSON; kg/lb)
  and vbt/sensors.py (Sensor Logger watch/phone, any IMU CSV; gravity estimated from raw
  accel). Validated on the Nov 1 watch's raw accelerometer: with gyro, gravity within 0.6°
  median and velocities within 0.004 m/s of Apple's; accelerometer-only, rep counts ±1,
  velocity ~0.07 m/s worse. Sensor placement "bar" counts every lift from height.
- 2026-11-14: third workout (Full Body A, 23 sets / 7 exercises, full 65 min recording, no
  gaps). First real cross-day test. Auto windows: 13/23 right; fixed by hand and marked
  reviewed: squats shifted by one set (warm-up motion taken as set 1), deadlift sets 4-5 and
  leg curl 1 on setup motion, leg curl 2 and pulldown 1 cut in half. Hammer curls left
  `unsure` (watch arm 10 and 6 curls vs 12 and 7 logged; same 10-for-12 as Nov 1: ask user).
  Cause found for squat double counts: the 0.2 Hz position band-pass splits a slow rep into
  the real cycle and a zero-travel ghost. Fix: ghost-cycle rejection in `analyze_set`
  (`GHOST_ROM` 6% of typical travel, rest-at-top lifts, reps >= 3 s apart). Same two workouts
  before -> after: log-guided recall 83.7 -> 95.4% (Nov 14: 66.7 -> 90.5%), IoU 0.63 -> 0.73,
  sensor-only found 81 -> 86%, reps exact 23 -> 26%, readiness 9.3% unchanged; Nov 1 and
  RecoFit unchanged (28.9% / 76.3%). Readiness is now cross-day only (Nov 1: 13.6%,
  Nov 14: 4.8%); the earlier 36% was same-day and optimistic. Velocity is now hidden when
  fewer than half of a set's cycles are plausible. Open: slow deadlifts, mid-set pauses,
  leg curl, pulldown naming (see docs/IMPROVING.md). Nothing adopted by vbt.personal:
  bench, deadlift and pushdown have 2 workouts but no learned signal beats generic held-out.
- 2026-11-22: fourth workout (Full Body A, 24 sets / 7 exercises, 61 min, no gaps), reviewed.
  Auto placement 21/24; fixed by hand: both 120 kg deadlifts (found by their floor-contact
  spikes, 5 per set) and two undeclared supersets (pulldown + pushdown, hammer curl + lateral
  raise; pulldown = arm overhead while upright). Fix: ghost-cycle rejection for deadlift at
  counting time (not in evidence): log-guided recall 94.0 -> 100% (all 4 heavy deadlifts of
  Nov 14 + 22), IoU 0.756 -> 0.800, readiness 25.4 -> 26.9% (18/67), RecoFit unchanged;
  cost: Nov 14 one deadlift 5 -> 4. Found and fixed a scoring bug: evidence.json was keyed on
  sets.json mtime, so evaluate mixed evidence from old and new code (same code scored 26.9
  vs 23.9%); now keyed on content + code hash and refreshed before run/evaluate. Filter cache:
  evaluate 6.1 -> 4.3 min. `pipeline review` now also writes a whole-session overview.
  Later: the user is very unsure of the logged reps in the supersets (log 15-24) -> new
  `reps_unsure` flag (window + exercise checked, count untrusted): such sets feed detection
  and exercise prototypes but never rep-count learning, the count verdict, or exact-reps /
  readiness (denominator = sets with a trusted count: 57 of 67). Same 57 sets before/after:
  17 fully right (29.8%); the recorded 26.9 -> 29.8% is the denominator, not a gain.
  Lat Pulldown's learned gy/top setting (briefly adopted) rested on those counts and is no
  longer adopted (count evidence from 1 workout). Nothing is adopted now. Open: aliases Triceps Pushdown / Triceps Rope Pushdown and Lat Pulldown /
  Pulldown (Wide Parallel Grip) need the user's confirmation. Full approach review with a
  ranked plan: docs/REVIEW-2026-11-22.md.
- 2026-11-22 (later): public check demoted to an overfitting alarm for shared rep-counting
  code only (user: accuracy for them first); RecoFit cached as a 9.1 MB subset of the 114
  sets it uses (identical results, ~20 s vs a 1.56 GB download; not yet stored anywhere
  persistent: Drive uploads from here are limited to ~3 MB). First look added
  (`data/eval/first_look.json`, learning page squares): Nov 14 4.8% (1/21), Nov 22 42.9%
  (6/14 trusted-count sets), backfilled from the shadow tests committed with each workout.
  Restored the f19e526 scoreboard line (lost when I reset the eval files after a trial run).
- 2026-11-22 (later): user chose to commit the RecoFit subset to the repo
  (`data/public/recofit_subset.pkl.xz`, 9.1 MB, checksum-verified, attribution and licence in
  `data/public/README.md`). `python -m vbt.public` needs no download now (~20 s); rebuilding
  from the full file reproduces it byte for byte.
- 2026-11-29: fifth workout (Full Body A, 25 sets / 6 exercises, 68 min, no gaps), reviewed.
  Hevy API showed what the share text lacks: pushdown + hammer curl were a superset
  (superset_id). The 2 logged lateral raises were not done (user): removed from log.json.
  The export was zipped mid-save (Metadata.csv.aP2j etc.): the sensor loader now falls back to
  Sensor Logger temp copies. Drive downloads are blocked in the Default environment; the
  "Testing" environment allows them. Auto placement 23/25; fixed by hand: squat 90 kg cut 6 s
  short, first two pushdowns missed. First look: readiness 32.0% (8/25). Bug fixed:
  `--record` wrote a "first look" for Nov 1 (scored and tuned on many times); now only
  sessions absent from earlier history get one. Fix: deadlift counted from floor contacts
  when the window is known (`workout.floor_contacts`): report counts exact 3 -> 9 of 17
  checked deadlift sets, mean error 1.41 -> 0.47, better on all 4 workouts; scoreboard holds
  (Nov 14 verdicts 76 -> 81%, sensor-only unchanged at 29.3%). Not used sensor-only (no net
  gain: block-wide -6 points readiness, rep-chain-only 3 fixed / 3 broken). Personal-learning
  error counts any value in [clean, all] cycles as right, which hid this (deadlift "94%
  exact"). Speed: `resample` slices by searchsorted instead of masking the whole recording:
  evaluate per session 177 -> 79 s, identical scores. Nothing adopted by vbt.personal. Open:
  bench +1 (unrack counted) on 9 of 20 sets; alias Triceps Pushdown / Triceps Rope Pushdown.
- 2026-11-29 (later): speed and tooling. Evaluate runs workouts in parallel (7 min 12 s ->
  1 min 18 s with the resample fix, identical scores; `--quick` 30 s), `run --all` in parallel
  (~4.5 min -> 48 s; evidence refreshed once up front, atomic analysis/shadow writes).
  New: `vbt.counts`, `pipeline zoom`, Hevy API JSON logs (supersets + exact start: log-recording
  offset -24 s vs -42 s from the share text), floor count in review titles, deadlift verdict
  range includes the floor count (label never contradicts the count shown). Environment
  "lift-telemetry" created (Drive + packages; setup script unproven until a fresh session).
  User: Triceps Pushdown (cable bar) and Triceps Rope Pushdown are different exercises
  (`data/aliases.json` "different").
- 2026-12-05: sixth workout (Full Body A, 18 sets / 6 exercises, 45 min, no gaps), reviewed.
  Hevy API log; the recording started 3 min after the Hevy clock. Auto placement 18/18, all
  windows checked and kept. First look: readiness 11.1% (2/18; 16 found, 12 named). New
  exercise: Single Arm Lateral Raise (Cable), a different exercise from the dumbbell raise
  (user; aliases.json). Pulldown set 1 reads 8 for 12 logged; user unsure, maybe 8 ->
  `reps_unsure` (readiness denominator 17, 11.1 -> 11.8% is the denominator, not a gain). With this workout vbt.personal adopted
  its first learned setting: Triceps Rope Pushdown counted from gz/bottom (3 workouts,
  held-out error 0.62 -> 0.00). But sensor-only readiness fell 29.3 -> 21.0%: tried as a
  hypothesis on every segment, the learned signal found tidy "reps" in other exercises.
  Fix: sensor-only mode uses generic rep signals (hypotheses and counting; recounting with
  the learned one after naming still lost 4 exact counts). Readiness 21.0 -> 27.0%, better
  on 4 workouts, Dec 5 unchanged, log-guided detection unchanged (recall 0.973, IoU 0.848).
  The rest of the drop is naming: one more rope workout moved prototypes, so rope and bar
  pushdown (same motion) swap names on Nov 1 / 14. Tried: session-balanced prototypes
  (no change, reverted).
- 2026-12-27: ultimate platform upgrade + zero-regression algorithm wins.
  * `vbt/align.py`: `auto_supersets=True` in `detect_sets` (root cause of Nov 29 missed sets
    #20-22: `log.json` listed `'Hammer Curl'` vs `'Hammer Curl (Dumbbell)'`; interleaves
    adjacent runs when skipped or score < 0.5, maps windows back to `logged_sets` order) +
    `pca_axis` in `_window_score` cache key. Full `vbt.evaluate` vs `441f0c0`: recall
    `0.967 -> 1.000` (92/92), IoU `0.818 -> 0.843`, Nov 29 recall `0.88 -> 1.00`, IoU
    `0.861 -> 0.954`, `rep_count_mae 0.174 -> 0.080` (`verdict_consistent 0.826 -> 0.800`
    solely from denominator expanding `23 -> 25` sets after finding #20-22).
  * `vbt/infer.py`: `bouts_guard` (2-bout unilateral lifts must show 2 bouts of >= 2 reps in
    sensor-only mode). Sensor-only `named 50 -> 51` (`54.3% -> 55.4%`), `reps_exact 28 -> 30`
    (`34.1% -> 36.6%`), Nov 22 `named 9 -> 10` & `reps_exact 6 -> 8`, `readiness 29.3%` and
    `false_sets 17` held; RecoFit unchanged (`28.9%` exact / `76.3%` ±1 / `76.5%` recog).
    Tested and rejected (logged in `docs/IMPROVING.md`): adding `physics_features` into
    `FEATURES` (`80/87 -> 78-79/87`), standalone `visible=False` skip (`found 82 -> 80`),
    relaxed `eff_rom` gate (`false_sets 17 -> 48`), `_is_unrack` 2-of-3 vote (0 triggers),
    and `SetNoiseFilter` (`found 82 -> 79-80`).
  * New modules & apps (52/53 pytest pass, 1 skipped without httpx): `vbt/calibrate.py`
    (1-set Map Once with `pca1` + DTW), `vbt/fatigue.py` (0-100 failure score, RIR/RPE,
    effective reps, form-slip warnings, HR zones), `vbt/sensors.py` + `vbt/ingest.py` +
    `vbt/pipeline.py` + `report.html` (HR preservation + failure/form display, no learning
    content in workout reports), `vbt/data/exercises_catalog.json` (231 distinct exercises) +
    `vbt/catalog.py`, `vbt/recovery.py` (VBT-weighted decay, overrides, 6-axis radar, SVG
    body map), `vbt/planner.py` (overload, PRs, workout generator, kg/lb plate calculator),
    `vbt/portability.py` (stdlib Motra `.xlsx`/`.csv`, Strong, Hevy importer/exporter),
    `vbt/mcp_server.py` (12 tools + 4 `vbt://` resources, stdio + HTTP `/mcp`),
    `vbt/dashboard.py` + `reports/dashboard.html`, `vbt/app.py` + `vbt/static/index.html`
    (5-tab FastAPI studio), `vbt/watch_sync.py` (`profile_bundle.json`), and clean-room
    SwiftUI iOS 17+ / watchOS 10+ app scaffold under `apple/`.
  * Checked later the same day against master on all 5 workouts: rep counts, windows and
    velocities in reports identical, log-guided and sensor-only equal or better, but not
    regression-free: Nov 1 `recall_invisible_set` fell 1.00 -> 0.73 (a wrong auto-superset),
    and the test suite failed because `fastapi` was in no requirements file. Both fixed below.
- 2026-12-27 (later): merged the Dec 5 branch and gemini-overhaul, then exercise fingerprints.
  * Superset cutoff 3.0 -> 4.0 points: the one real undeclared superset gains 7.4, the best
    wrong pair 3.1 (all eligible pairs of 5 workouts measured).
  * `vbt/fingerprint.py`: nearest 3 stored average reps, tempo- and start-free. Known window,
    own workout left out: named 86 -> 98 of 104 (all 6 misses are bar pushdown read as rope).
  * Sensor-only on fingerprints, 110 sets, same 5 workouts: found 98 -> 101, named 67 -> 88,
    exact 31 -> 46 of 99, readiness 27.3 -> 45.5%, false sets 25 -> 8. Better on every workout
    except Nov 1 found 22 -> 20 (one of the two had been "found" as a 12-rep leg curl).
  * Racked lifts (bench, squat, press) drop at most one unlike cycle per end (re-rack).
  * Found: the learned rep signals from vbt.personal made reports worse (3 of 12 sets exact on
    unseen workouts vs 8 of 12 generic). The adoption test called any count between clean and
    all cycles right, and let a workout vouch for itself. Now strict, across workouts only, and
    off for racked and floor lifts; nothing is adopted. Report counts exact 44 -> 65 of 99,
    total miss 85 -> 60 reps, +-1 unchanged (87), no workout worse.
  * RecoFit unchanged (28.9 / 76.3 / 76.5%). Caveat: these rules were designed on the same 5
    workouts (thresholds re-chosen without each scored workout gave 63 instead of 65), so the
    next workout's first look is the real test.
- 2026-12-27 (later): exercise pages (user liked the Torq exercise view, asked for the name on
  top and speed x weight over time). `vbt/exercises.py` + `vbt/templates/exercises.html`.
  * A set's speed = mean of its 3 fastest trusted reps (`rep_speeds` in analysis.json); warm-ups are
    compared only with warm-ups, working sets with working sets. Trusted =
    plausible, looks like the stored reps, travels 0.5-1.6 x the usual distance. "Faster" or
    "slower" only beyond 2 standard errors of the user's own same-day, same-weight spread.
  * Found: deadlift velocities are mostly wrong. Floor contacts upset the integration, so the
    lifting phase reads ~3.5 s and 1.4-1.8 m (real travel ~0.55 m). Only 2 of 21 deadlift sets
    have a trusted speed; the page says so. The workout reports still show the old values.
  * The unrack / re-rack cycle is now left out of the features learned from racked sets: it had
    shifted a Nov 1 bench window (IoU 0.765 -> 0.760); back to 0.765, counts unchanged.
  * User: Back Squat (Nov 7) is the same exercise as Squat (Barbell) (`data/aliases.json`).
- 2026-12-31: AirPods as a second sensor (user will record them from now on). `vbt/head.py`,
  `head_25hz.csv.gz` on the watch clock, `--airpods` for a separate export, an AirPods column in the
  report. Built from Sensor Logger's docs, confirmed by the
  first real recording the same day (next entry).
  * AirPods never set a count until they are closer to the log than the watch over >= 2 checked workouts and
    worse on none (`head.earned`). Reason, measured with the watch's own motion as a stand-in for the
    head: squats exact 13 of 19 (watch 18), deadlifts 3 of 17 (watch 9); mostly +1, the unrack.
  * Without AirPods nothing changes: all 138 sets of the 6 workouts identical.
  * Next, once 2 workouts have them: drop the unrack cycle from the head count (fingerprint idea),
    and try `head.travel_cm` for naming and for rejecting false sets in sensor-only mode.
- 2026-12-31 (later): seventh workout (squat focus, 19 sets / 8 exercises, 35 min, no gaps), the first
  with AirPods, reviewed. First look: readiness 31.6% (6/19; 13 found, 11 named).
  * AirPods: `Headphone.csv`, 50 Hz, acceleration in g, 100% of the workout, clock lag 0.0 s, recorded
    next to the watch from the iPhone. Squats: AirPods 6, 6, 4 vs log 6, 5, 3 (watch 5, 5, 3). They caught
    the rep the watch missed and added one on the other two (likely the unrack). Watch keeps the count.
  * Auto windows 15/19. The user's start / stop taps (`Annotation.csv`) settled the four leg machine sets
    (three missed, one on walking); lateral raise 2 trimmed by hand. Taps are not read by the code yet.
  * Leg extension and leg curl are invisible to the watch (hands on the grips: 0.20-0.45 m/s^2, every
    other checked set >= 0.68). Learned from, they cost older workouts 5 placed sets (recall 1.00 ->
    0.93). Fix: `library.WATCH_STILL` keeps such sets out of the exercise model; the 5 older workouts
    are back at recall 1.00. AirPods heights gave 6-14 for 12, so no help there either.
  * `vbt.personal` had adopted a leg curl signal 7.5 reps off on held-out sets: with no generic signal to
    beat, anything passed. It must now be within 1 rep on average (`MAX_ERR_ALONE`). Nothing is adopted.
  * Sensor-only readiness 45.5 -> 40.7%: this workout (31.6%) plus 3 older sets that turned (Nov 1, 14,
    Dec 5, one each) with today's fingerprints in the library. Leaving the still sets out of the
    fingerprints too was tried: 41.5%, but Nov 1 lost an exact count, so not kept.
  * Reports and the learning page now declare UTF-8 (symbols were garbled when opened locally).
  * Next: use the taps as set windows; drop the unrack cycle from the head count once 2 workouts have AirPods.
- 2026-12-31 (later): merged the two AirPods versions (Claude's `claude/airpods`, Antigravity's
  `feat/airpods-tracking`) on the user's request, on `claude/airpods-combined`.
  * Same 6 checked workouts: Antigravity's alone 39.0% readiness, recall 0.930; Claude's 40.7%, 0.969; combined
    40.7%, 0.969, worse on nothing. All 157 report counts and speeds unchanged. So the gain so far is
    abilities, not accuracy: posture, head line in the report, attaching AirPods later, pull-ups and dips,
    AirPods alone, iPhone app recording (Swift, never built here).
  * `vbt/head_motion.py` is Antigravity's physics, `vbt/head.py` Claude's counts and earning rule. One loader.
  * First test of the physics on real AirPods: right on every bench and squat set. Corrected: sensor-only
    setup trimming cut real reps (off), leg curl does not mean a flat head, 55 deg is not lying down. Details
    in docs/IMPROVING.md. Setup trimming in known windows is recorded and must earn the count.
  * Fixed: the head tilt line was measured against the set itself, so lying read as 0 deg.
