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
- Never commit raw sensor exports; the 25 Hz `sensor_25hz.csv.gz` is the stored copy.
- `sets.json` `source`: `auto` (detector), `reviewed`/`manual` (human-checked ground truth).
  Only mark windows reviewed after actually checking them.

## Goal
One day the user hands over **sensor data only** and gets the whole workout back (sets,
exercises, reps, velocity), tailored to how *they* lift. Every logged workout is training
data toward that. Two mechanisms carry it:
- `vbt/personal.py` learns per exercise, from checked sets: which rep signal and rest point
  count the user's reps best, whether setup/unrack cycles should count, a motion prototype,
  and personal tempo / range-of-motion / rotation norms. A learned setting replaces the
  generic one only with evidence from >= 2 workouts that also wins on held-out sets.
  `python -m vbt.personal` prints the current state.
- `vbt/infer.py` is the sensor-only mode. The pipeline and `vbt.evaluate` run it as a
  *shadow test*: log hidden, knowledge from other workouts only, scored against the log.
  "Readiness" = share of logged sets found, named and counted exactly. That number is the
  project's north star; report it after every workout.
- `vbt/live.py` (since 2026-12-27) is the live mode: names and counts during the set, one sample at a
  time, no log, no look-ahead. `python -m vbt.live [--plan]` (~60 s) scores it the same way as the shadow
  test, and it now beats `infer.py` clearly (57.6 vs 27.3% fully right). `apple/LiftEngine` is the same
  engine in Swift: after any change to live.py run `python apple/make_fixture.py` and `swift test`; the
  two must stay identical. Plan: `docs/BEAT-THE-FIELD.md`.
- **Learning is kept out of the workout reports.** `reports/<id>.html` is about that
  workout only. Everything about the system learning (readiness trend, per-workout shadow
  tests, learned per-exercise settings, scoreboard history) lives on one page,
  `reports/learning.html` (`python -m vbt.learning`; the pipeline rebuilds it), published
  as a single Artifact that is updated in place after every workout:
  https://claude.ai/artifact/L6TKF62UyjYP97cihDmz83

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
- 2026-12-27: no new workout; asked to beat the Motra replacements. (1) New live mode (HMM per
  exercise with setup / finish states, `vbt/live.py`), 110 checked sets, other workouts only: found
  98 -> 108, named 67 -> 98 (105 knowing the day's exercises), exact 30 -> 57 of 99, fully right 27.3 ->
  57.6%, unmatched detections 30 -> 0; worse only on Nov 1 (8 -> 7). Dec 5 untouched test: 8/17
  exact, 17/18 named. Swift port gives identical reps, sets and speeds on all five workouts. (2) Found
  while checking its rep speeds: **up and down were swapped** in `core.vertical_acceleration`, so
  every speed in every earlier report was the lowering phase. Fixed; speed vs weight r bench -0.78
  -> -0.89, squat -0.74 -> -0.96, deadlift -0.56 -> -0.95. Reports rebuilt; velocity notes of 5
  sessions withdrawn (`withdrawn_2026_12_27` in notes.json). Reports published before this date
  still show the old speeds. Set finding and `infer.py` scores unchanged; report counts exact 42 ->
  46% (bench 33 -> 48%), Nov 1 rep_count_mae 0.364 -> 0.409. RecoFit 28.9 -> 28.1% exact, within 1
  76.3 -> 78.1%. (3) Logged counts look like targets on high-rep sets (Dec 5: 16 bench and 10 squat logged,
  13 and 8 by both the live mode and an independent count of lifts): ask the user before tuning counts further.
