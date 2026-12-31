# Lift Telemetry for Apple Watch and iPhone

The watch records wrist motion and heart rate, and the shared `LiftTelemetryKit`
package segments reps and estimates velocity on device. The iPhone app handles
profile sync and session export.

## Layout

| Path | Purpose |
| --- | --- |
| `project.yml` | XcodeGen spec; the `.xcodeproj` is generated |
| `Config/` | Local signing settings |
| `Packages/LiftTelemetryKit/` | Models, signal engine, export writer |
| `LiftTelemetryIOS/` | iPhone app sources (SwiftUI entry point, sync, export) |
| `LiftTelemetryWatch/` | Watch app sources (workout session, Core Motion, App Intents) |
| `Generated/` | Info.plist and entitlements written by XcodeGen |

Both app source directories must exist, each with an `@main` app, before
`xcodegen generate` and a build can succeed. This scaffold supplies the project,
configuration and package only. The sync, UI and Action Button sections below
describe behaviour those app sources must implement.

## Requirements

- macOS with Xcode 16 and the iOS and watchOS platforms installed
- XcodeGen 2.38 or newer: `brew install xcodegen`
- iPhone on iOS 17+, paired with an Apple Watch on watchOS 10+
- An Apple ID added under Xcode > Settings > Accounts

## Build and install

```sh
cd apple
cp Config/LocalSigning.xcconfig.example Config/LocalSigning.xcconfig
# Edit DEVELOPMENT_TEAM and APP_BUNDLE_ID
xcodegen generate
open LiftTelemetry.xcodeproj
```

1. Enable Developer Mode on both devices: Settings > Privacy & Security >
   Developer Mode. The option appears after the device has been connected to Xcode.
2. Connect the iPhone, unlock both devices, and accept the trust prompts.
3. Select the `LiftTelemetryIOS` scheme and your iPhone, then Run. The watch app
   is embedded in the iPhone app.
4. If it does not appear on the watch, open the iPhone Watch app and install it
   under Available Apps, or run the `LiftTelemetryWatch` scheme on the watch.
5. Grant Health and Motion access on first launch.

Apps signed with a free personal team expire after 7 days; run again to renew.
Rerun `xcodegen generate` after changing `project.yml` or adding source files.
Add these to `.gitignore`: `apple/*.xcodeproj`, `apple/Generated/`,
`apple/Config/LocalSigning.xcconfig`.

To compile the package alone:

```sh
swift build --package-path Packages/LiftTelemetryKit
```

## Sync profile_bundle.json

1. Produce `profile_bundle.json` with lift-telemetry on your computer.
2. AirDrop it to the iPhone or place it in iCloud Drive. With the phone connected,
   Finder > iPhone > Files also accepts it.
3. Import it in the iPhone app, which should decode it using `ProfileBundle.load(from:)`.
4. The iPhone app sends it to the watch with `WCSession.transferFile`. Delivery is
   queued, so open the watch app if it does not arrive promptly.

Example bundle:

```json
{
  "schema_version": 1,
  "generated_at": "2025-01-15T09:30:00Z",
  "exercises": [
    {
      "id": "bench_press",
      "name": "Bench Press",
      "muscles": ["chest", "triceps"],
      "mvt_mps": 0.17,
      "rom_m": 0.42,
      "concentric_direction": "up",
      "requires_eccentric_first": true,
      "prototype": {
        "features": {
          "gravity_x": {"mean": 0.1, "std": 0.15},
          "rom_m": {"mean": 0.42, "std": 0.06},
          "concentric_s": {"mean": 0.9, "std": 0.3}
        }
      }
    }
  ],
  "muscle_recovery": [
    {"muscle": "chest", "recovery_pct": 82.0}
  ]
}
```

Prototype features understood by the engine: `gravity_x`, `gravity_y`,
`gravity_z`, `gyro_rms`, `accel_rms`, `rom_m`, `concentric_s`. At least three must
be present for a profile to be matched.

## Action Button (Apple Watch Ultra)

The watch target must expose an App Intent through `AppShortcutsProvider`.
A `StartWorkoutIntent` implementation also allows selection as a workout app.

1. Open the watch app once so watchOS registers its intents.
2. On the watch, open Settings > Action Button.
3. Choose Workout and select Lift Telemetry, or choose Shortcut and select its
   start-set shortcut.

Other watch models can run the same shortcut from the Shortcuts app or a complication.

## Export to lift-telemetry

1. End the session on the watch and wait for its files to reach the iPhone.
2. Share the session folder from the iPhone app, or copy it from Files > On My
   iPhone > Lift Telemetry.
3. Keep these four files together and pass the folder to the lift-telemetry importer:

| File | Columns or contents |
| --- | --- |
| `WristMotion.csv` | `time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,gravityX,gravityY,gravityZ,accelerationX,accelerationY,accelerationZ,quaternionW,quaternionX,quaternionY,quaternionZ` |
| `Headphone.csv` (optional, AirPods) | Same as `WristMotion.csv` plus `devicelocation` (`left`/`right`/`default`), captured on iPhone via `CMHeadphoneMotionManager` (`HeadphoneMotionTracker.swift`) |
| `HeartRate.csv` | `time,seconds_elapsed,bpm` |
| `Metadata.csv` | `version,device name,recording epoch time,recording time,recording timezone,platform,appVersion,device id,sensors,sampleRateMs,standardisation,platform version` |
| `log.json` | Session, set and rep data with snake_case keys |

`time` is Unix nanoseconds and `recording epoch time` is Unix milliseconds.
Rotation is rad/s. Gravity and user acceleration are in g with Core Motion signs.

### Verify the schema first

The Python sources were not available when this scaffold was written. The CSV
headers follow the Sensor Logger layout, and the JSON keys are a proposed contract.
**Compatibility with `vbt/sensors.py` and `vbt/logs.py` is unconfirmed.** Before
recording real sessions, compare those files, and the `profile_bundle.json`
producer, with `SessionExportWriter.swift` and `Models.swift`. Check column names,
acceleration units and signs, and required JSON keys, then import a short test session.

## Interpreting the metrics

Velocity comes from the wrist, not the bar. Zero-velocity corrections limit drift,
but wrist rotation and exercises with little vertical travel reduce accuracy.
Failure score, RIR and effective reps are uncalibrated heuristics, not medical
advice. Validate them against video or a bar sensor before relying on them.
