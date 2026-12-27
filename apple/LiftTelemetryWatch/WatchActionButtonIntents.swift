import AppIntents
import LiftTelemetryKit

enum LiftWorkoutStyle: String, AppEnum {
    case strength

    static let typeDisplayRepresentation: TypeDisplayRepresentation = "Workout"
    static let caseDisplayRepresentations: [LiftWorkoutStyle: DisplayRepresentation] = [
        .strength: "Strength Training",
    ]
}

/// Assignable to the Action Button. Once running, further presses mark sets.
struct StartLiftIntent: StartWorkoutIntent {
    static let title: LocalizedStringResource = "Start Lifting"
    static let description = IntentDescription("Starts a velocity-tracked strength workout.")
    static let openAppWhenRun = true

    static var suggestedWorkouts: [StartLiftIntent] { [StartLiftIntent(style: .strength)] }

    @Parameter(title: "Workout")
    var workoutStyle: LiftWorkoutStyle

    var displayRepresentation: DisplayRepresentation {
        LiftWorkoutStyle.caseDisplayRepresentations[workoutStyle] ?? "Strength Training"
    }

    init() {}

    init(style: LiftWorkoutStyle) {
        workoutStyle = style
    }

    @MainActor
    func perform() async throws -> some IntentResult {
        await WatchWorkoutManager.shared.start()
        return .result(actionButtonIntent: MarkSetIntent())
    }
}

/// First press ends the set; the next press confirms weight and reps.
struct MarkSetIntent: AppIntent {
    static let title: LocalizedStringResource = "Mark Set"
    static let description = IntentDescription("Ends the current set, or confirms the one awaiting review.")
    static let openAppWhenRun = true

    @MainActor
    func perform() async throws -> some IntentResult {
        WatchWorkoutManager.shared.markSet()
        return .result(actionButtonIntent: MarkSetIntent())
    }
}

struct StopLiftIntent: AppIntent {
    static let title: LocalizedStringResource = "Stop Lifting"
    static let description = IntentDescription("Ends the workout and exports the session.")
    static let openAppWhenRun = true

    @MainActor
    func perform() async throws -> some IntentResult {
        await WatchWorkoutManager.shared.stop()
        return .result()
    }
}

struct LiftShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: StartLiftIntent(style: .strength),
            phrases: ["Start lifting with \(.applicationName)"],
            shortTitle: "Start Lifting",
            systemImageName: "figure.strengthtraining.traditional"
        )
        AppShortcut(
            intent: MarkSetIntent(),
            phrases: ["Mark set in \(.applicationName)"],
            shortTitle: "Mark Set",
            systemImageName: "checkmark.circle"
        )
        AppShortcut(
            intent: StopLiftIntent(),
            phrases: ["Stop lifting with \(.applicationName)"],
            shortTitle: "Stop Lifting",
            systemImageName: "stop.circle"
        )
    }
}
