# Improving detection and analysis

The step-back review of the whole approach (failure breakdown, correctness, efficiency,
newer methods, ranked plan) is in `docs/REVIEW-2026-11-22.md`.

Every reviewed workout, from any sensor and any log, is a labelled example. The loop:

1. **Add a session** (`python -m vbt.pipeline new …`) and review it (`… review`), fixing
   `sets.json` where the detector was wrong, then mark it `"source": "reviewed"`.
2. **Measure**: `python -m vbt.evaluate --record`. It runs, for every reviewed session, the
   detector with an exercise model trained on the *other* sessions, and reports
   - detection recall and IoU per session,
   - robustness: a set done but not logged, and a logged set the watch can't see,
   - rep-count agreement between auto and checked windows,
   - leave-one-session-out exercise classification.
   `data/eval/history.jsonl` keeps one line per run with the commit hash.
3. **Change one thing**, re-run step 2, keep it only if it doesn't hurt any session.
4. `python -m vbt.pipeline run --all` to refresh every report.

## Which way is up (2026-12-27)
Apple's user acceleration points against the movement. The code projected it the wrong way, so up
and down were swapped everywhere and every "concentric" speed was the lowering phase. Shown on
checked sets without trusting any convention: all 19 squats "started by going up", the bar was
"rising" before 62 of 64 deadlift floor contacts, hand height ran against the forearm's swing in
11 of 11 curl sets (median r -0.96). Fixed in `core.vertical_acceleration`.

Speeds are now measured over the lifting phase only, found on `workout.drift_free_velocity`
(running-median drift removal, no high-pass). Heavier must be slower; speed vs weight over the 63
checked barbell sets:

| | before | now |
|---|---|---|
| bench | -0.78 | -0.89 |
| squat | -0.74 | -0.96 |
| deadlift | -0.56 | -0.95 |

Counting: the peak rules were tuned on the swapped signal. Turning it over for everything gives
public RecoFit exact 28.9 -> 41.2%, bench 33 -> 48%, but squat 68 -> 11% and readiness 27.3 -> 19.2%.
So `counting_signal` stays as tuned; only bench reports (known window) count the right way up.
The old bench "+1" was the filter ringing on the first and last half rep, not the unrack.

**Next, measured but not adopted:** count barbell reps as lifts in `drift_free_velocity`
(`workout.find_lifts`), untuned: bench 17/27 exact (reports 13), squat 16/19 (13), pulldown 7/10 (5).
Deadlift 8/17 is worse than floor contacts (9).

## Live mode (2026-12-27): `vbt/live.py`
Keyword spotting for lifts: an HMM per exercise (setup states, 10 rep phases, finish states) against
a background model, trained by aligning each checked window to exactly its N reps. Leave-one-workout-out,
no log, no look-ahead, 110 checked sets (99 with a trusted count):

| | `infer.py` | `live.py` | + knows today's exercises |
|---|---|---|---|
| found | 98 | 108 | 108 |
| named | 67 | 98 | 105 |
| reps exact | 30 | 57 | 57 |
| reps within 1 | 63 | 80 | 80 |
| fully right | 27 (27.3%) | 57 (57.6%) | 57 |
| detections that match no set | 30 | 0 | 0 |

Per workout, fully right: Nov 1 8 -> **7**, Nov 14 3 -> 13, Nov 22 7 -> 11, Nov 29 7 -> 17, Dec 5 2 -> 9.
Dec 5 was held out of all design work; its first and only untouched score was 8/17 exact, 17/18
named (the 18th was a new exercise). Later fixes used it.

What made the difference: the setup / finish states (exact 24 -> 53 of 82 on the first four workouts).
They take the unrack and re-rack, which peak counting could not tell from reps.

Tried and dropped: scoring rep durations (-2 sets), 3 edge states, training on the count the motion
suggests instead of the logged one (-2), one model per kind of lift (names -16 without a plan).

## Toward sensor-only (the end goal)
Every report and every `vbt.evaluate` run includes a **shadow test**: `vbt/infer.py` gets
only the sensor data plus what `vbt/personal.py` learned from *other* checked workouts,
and is scored against the log (sets found, exercise named, reps exact → "readiness").

Baseline 2026-11-01 (only one checked workout, so same-day leave-one-set-out, optimistic):
21/22 sets found, 1 false set, 16 named correctly, 9 exact rep counts, readiness 36%.

What limits it now, and the fix each needs:
- **Slow reps (>= ~4.5 s each: heavy deadlifts, grinding squats)** sit at the 0.2 Hz edge of
  the position band-pass. Nov 14: deadlift 110 kg sets 4-5 were placed on setup motion and
  counted 9 and 5 for 5 and 3; their velocity is hidden. A wider band (0.08-0.12 Hz) shows the
  reps as clean square waves but breaks faster lifts and the chain test (measured: Nov 1
  consistent 16 -> 12). Needed: pick the band per set from the dominant period, or count on
  the wide band with its own chain rules. Ghost-cycle rejection (`GHOST_ROM`) already fixes
  the rest-at-top case (squat). 2026-11-22 (13 checked deadlift sets, 3 days): the same
  rule on deadlifts at *counting* time fixed detection of all 4 heavy sets (recall
  94 -> 100%) and +1 sensor-only set; prototypes built from the trimmed spans cost 2 sets, so
  evidence keeps every cycle (`ghost_bottom=False`). Kinematics of slow pulls are still poor
  (velocity unreliable); the per-set band and rest-anchored integration remain open.
  2026-11-29 (17 checked deadlift sets, 4 days): with a known window the count is now the
  number of **floor contacts** (`workout.floor_contacts`: jolt > 20x session median, up to
  2 s past the window, settle jolts dropped): exact 3 -> 9 of 17, mean error 1.41 -> 0.47,
  better on every workout. Not used sensor-only: over whole motion blocks it caught setup
  and plate jolts (readiness 29.3 -> 23.2%), over the rep chain it fixed 3 sets and broke 3.
  Open: an extra jolt before the first pull (bar set down / rolled in: Nov 29 110 and 130 kg)
  and soft touches at warm-up weights (Nov 1 60 kg).
- **Bench overcounts by one** (Nov 29: 5 of 7 sets, 9 of 20 over 4 days): the unrack lift-off
  is counted as a rep. The edge-extension rule adds it; a bench-specific "first cycle starts
  from the rack" test is the next thing to try.
- **Mid-set pauses** (pulldown set 1 on Nov 14: 4 pulls, 4.8 s pause, 4 pulls -> counted 4):
  the second chain is more than 4 s from the first and is dropped.
- **Barely visible machine work** (lying leg curl: 7-8 cm wrist ripple, twice per rep): "auto"
  channel picks different signals for two sets of the same exercise (10 and 25 for 12).
- **New exercises** can't be named sensor-only until seen once (Nov 14: squat, leg curl = 7 of
  21 sets), and names that may be the same lift need the user's word
  ("Lat Pulldown (Cable)" vs "Pulldown (Wide Parellel Grip)").
- **Edge cycles counted as reps** (setup pulls, unracking): biggest error. `personal.py` learns
  per exercise whether to skip them (`count_mode`) once two workouts agree; next step is a
  learned "edge cycle" detector from flagged reps in checked sets.
- **Exercises sharing a pose** (deadlift / split squat / hammer curl hang the arm the same
  way): rep-shape features are now in the prototypes (`workout.rep_shape`, +1 set named on
  Nov 1); more checked sets are what's left. Tried and rejected: rhythm features
  (concentric/eccentric share), which cost 2 sets.
- **Set-vs-noise rule** (`infer.is_set`) is hand-tuned on one day. Checked workouts provide
  labelled negatives for free (candidates that matched no logged set): replace the rule with
  a learned filter once ~5 workouts exist.
- **Split squat legs** sometimes merge into one bout without the log's per-side hint.
- **A neural model** (1D CNN on raw windows, as in published wearable-lifting pipelines) only
  makes sense once a few hundred checked sets exist; until then prototypes are the right size.

## Public benchmark (across people)
Role since 2026-11-22: an overfitting alarm for the shared rep-counting code, not a veto
(see CLAUDE.md). The user's own workouts decide; the first-look score
(`data/eval/first_look.json`) is the headline.

`python -m vbt.public` (data: `data/public/`, a 9.1 MB subset) scores rep counting and cross-person exercise
recognition on the RecoFit dataset (Morris et al., CHI 2014; forearm IMU, 50 Hz, true rep
counts). Published bar: reps within +-1 93%. Ours after 2026-11-06: 76% (exact 29%), mean
error -0.40; recognition leave-one-person-out 77% (8 exercises). The gap to 93% is the main
algorithmic headroom in rep counting; look per exercise in the tool's output.

Tried and rejected (don't repeat without new evidence):
- gradient boosting / random forest for exercise naming (2026-11-29, 92 checked sets, 11
  exercises, leave-one-workout-out, checked windows): current prototypes 80/87 (92%),
  random forest + rep shape 86%, LightGBM + rep shape 82%, LightGBM summary features 77%.
  Too few sets per exercise (2-20) for trees; naming is not the bottleneck anyway (92% with
  the right window vs 54% sensor-only: the loss is in finding the windows). Retest at ~300 sets;
- rest-anchored (ZUPT) height for deadlift counting, stillness from |a| < 0.5-0.8 m/s² and
  gyro: 3-6 of 13 checked deadlift sets exact depending on the threshold (generic: 2-3);
  too threshold-sensitive at 25 Hz to adopt (2026-11-22);
- one wider position band for every set (0.15 / 0.10 / 0.08 Hz low cut): fixes slow deadlifts,
  costs 2-4 consistent sets on Nov 1;
- half-rate test by autocorrelation (lag 2T vs T): only caught 1 of 6 double-counted sets;
- ghost-cycle threshold above 6% of typical travel, or without the >= 3 s spacing condition:
  each cost RecoFit sets (exact 28.9 -> 26.3%);
- rhythm features (concentric/eccentric share) for recognition: -2 sets on Nov 1;
- peeling unusual first/last reps by shape, range of motion or tempo: edge reps are real
  reps whose kinematics are poorly estimated; every variant cut exact counts.

## Where the algorithms live
| Stage | Code | Main knobs |
|---|---|---|
| Ingest / 25 Hz store | `vbt/ingest.py` | anti-alias cut-off |
| Rep detection per exercise | `vbt/workout.py` (`PROFILES`, `find_turnarounds`, `analyze_set`) | channel, rest point, bouts, `rel_prom`, plausibility flags |
| Set candidates | `vbt/align.py::candidate_runs` | prominence thresholds, run regularity |
| Log-guided alignment | `vbt/align.py::align_sets` | count / regularity / clean-fraction / ROM weights, rest limits, orientation & ROM consistency, skip costs |
| Exercise model | `vbt/library.py`, `vbt/align.py::CentroidModel` | features (`FEATURES`), temperature |
| Personal learning | `vbt/personal.py` | `MIN_SESSIONS`, `MIN_GAIN`, candidate signals |
| Sensor-only mode | `vbt/infer.py` | candidate runs, `is_set` thresholds, join gaps |
| Report | `vbt/pipeline.py`, `vbt/templates/report.html` | — |

## Partial review
A reviewed `sets.json` may mark sets `"unsure": true` (exercise or set couldn't be verified;
not scored anywhere, not learned from) or `"skipped": true, "not_recorded": true` (done while
the sensor was paused; scored only as "correctly left out"). Learning uses checked sets only.

## Baseline (2026-11-01, one reviewed session)
22/22 sets found, mean IoU 0.76; 18/21 when one set is missing from the log; inserting an
invisible machine set leaves the real sets intact but the fake set is placed on a fidget
window instead of being skipped. With one session the weights are tuned on that session:
treat the numbers as optimistic until more reviewed sessions exist.

## Known weak spots → ideas, roughly by value
1. **Sets done but not logged** shift neighbours. Idea: allow "unlogged set" as an explicit
   DP state with its own reward when a strong rhythm run sits between two logged sets.
2. **Invisible exercises** (machines, pull-ups) get placed on noise. Idea: a learned
   "lift-likeness" score (ROM, smoothness, rep regularity) from reviewed sets; skip below it.
3. **Edge cycles** (unrack, setup pull, re-rack) inflate counts. Idea: per-profile templates
   of a clean rep from the library; score each cycle by template correlation.
4. **Exercise model** is a nearest-centroid on 16 set features. With 5+ sessions: per-rep
   features, a small gradient-boosted model, and calibrated probabilities in the DP.
5. **Velocity accuracy**: compare with a known reference once (e.g. a phone-filmed bar path or
   a VBT device) to calibrate the per-exercise bias.
6. **Per-exercise MVTs** and e1RM trends once a lift has been ramped in several sessions.

7. **New sources**: the first real recording from a phone, a bar-mounted sensor or another
   IMU will need a check of sign convention, axis units and placement handling
   (`vbt/sensors.py`); add it as a test fixture once verified.
8. **New log formats**: add a parser to `vbt/logs.py` with a test whenever a new app's export
   shows up.

9. **Recording gaps** (2026-11-07: the watch paused 16x, 39% lost). Gaps are now marked
   (`valid` column, `meta.coverage`) and never filled with motion. Next: the aligner could use
   gap positions explicitly (a logged set whose rest-timing points into a gap = "not recorded"),
   and heart rate, which kept going, could place sets inside motion gaps.
10. **Supersets / order changes**: declared supersets are interleaved (`--superset "A + B"`).
   Undeclared order changes still break the ordered alignment; an order-free assignment
   (match by exercise signature, then by time) would remove the assumption.
11. **Exercise names differ between apps/days**: user-confirmed groups in `data/aliases.json`
   win (the user confirmed Nov 1 vs Nov 7 names, e.g. "Lat Pulldown" = "Pulldown (Wide
   Parellel Grip)"); otherwise `workout.same_exercise` groups names with the same words,
   equipment ignored, strict on purpose. Ask the user when a new name looks like a known one.

## Data that would help most
- **An unbroken recording.** Nov 1 (no gaps) recorded location, barometer, compass and
  magnetometer too; Nov 7 (16 gaps) only motion + heart rate, and Sensor Logger had updated
  1.68 -> 1.68.1. Keep the Nov 1 sensor selection and Sensor Logger on screen; don't open
  another watch app mid-workout.
- Say when exercises were done as a superset or out of log order.
- Keep the watch on the same wrist and fit every session.
- For alternating dumbbell work, note in Hevy whether reps are per arm.
- Once in a while, ramp a main lift to a heavy single or double pulled at max intent: that
  anchors the load-velocity profile.
- Sensor Logger can record markers; a tap at the start of each set would give exact ground
  truth for free.
