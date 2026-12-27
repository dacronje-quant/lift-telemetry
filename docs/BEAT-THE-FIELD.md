# Beating the Motra replacements

What the apps offer (list from r/getmotra, 2026-12-27, plus Riven's own exercise catalog and
OpenMotra's source code), what we have, and what to build next. Our numbers: 5 checked workouts,
110 sets, every workout scored with a model that never saw it.

## Where we stand

| | Best of the others | Us today |
|---|---|---|
| Works during the set | Riven, PepCoach, OpenMotra and others | Engine yes (Python + Swift, identical), **app no** |
| Names your exercises | no figure found | 98 of 110; 105 when it knows today's plan |
| False sets | no figure found | 0 |
| Reps within 1 | Torq: 92%, its own claim (quoted on Reddit) | 80 of 99 (81%) against a log that is itself off in places |
| Speed of each rep | Riven, Gymatic, OpenMotra | Yes; speed vs weight r -0.89 / -0.96 / -0.95 |
| Effort score | Riven 0-100 | Prototype: predicts your own RPE to 0.56 on unseen workouts |
| Learns a new exercise | Torq: one set | One set in a first test: split squat was named from the next set on, leg curl was not |
| Hands-still lifts | Riven: 397 of 509 exercises are logged by hand | Not yet. AirPods + phone in pocket |

No app was run on these recordings, so this is not a head-to-head. Accuracy claims of others are
their own. Riven has no recorded workouts on the user's account to compare with.

## What we can do that they can't
1. **Be right for one person.** They train on thousands of people; this trains on you, and shows its
   score on workouts it has not seen. I found no other app that does.
2. **Know the plan.** Hevy already holds today's routine. It settles look-alike lifts (rope vs bar
   pushdown) and fills in the weight, the one thing no sensor sees.
3. **Effort in your own words.** RPE predicted from rep speed, calibrated on the RPE you log, per lift.
   Held-out error: deadlift 0.33 (guessing your average: 0.66), bench 0.72 (1.02), squat 0.70 (0.79:
   not useful yet). 35 sets, so treat it as promising, not proven.

## Next steps, in order
1. **True rep counts.** The best use of one workout: say the count aloud or film the high-rep sets. On
   Dec 5 the traces show 13 bench reps for 16 logged and 8 squats for 10. Until that is settled, exact
   counts can't be scored fairly, or tuned further.
2. **AirPods, recorded now.** Sensor Logger records "Headphone Motion" on the iPhone next to the
   watch. Two workouts are enough to see what the head adds for squats, pull-ups, dips and push-ups. It
   will not help on leg curl or leg press (the head is still too); there the phone in a pocket might.
   AirPods motion reaches the iPhone; on the watch developers report it as unavailable, so the
   phone has to be nearby.
3. **Watch app.** `apple/LiftEngine` + a workout session, a rep counter with a tap per rep, rest timer,
   weight from Hevy, and a "that was wrong" button that retrains. An hour of training costs the engine
   under a second of computing. No Mac needed to build: GitHub's macOS machines are free for public
   repositories. Putting it on a watch needs a paid Apple developer account (TestFlight).
4. **Effort score** from step "Effort in your own words", shown after each set.
5. **Learning on the wrist**: port `LiveModel.add` so a new exercise needs no computer.

## On copying
OpenMotra (iPhone + watch app, GPLv3) solves a lot of app plumbing. Building on it makes our app GPLv3
too. Nothing from it was used here.
