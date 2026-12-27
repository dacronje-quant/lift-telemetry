import LiftTelemetryKit
import SwiftUI

struct WatchActiveWorkoutView: View {
    @Environment(WatchWorkoutManager.self) private var manager
    @State private var showsMapping = false
    @State private var confirmsStop = false

    var body: some View {
        Group {
            if manager.phase == .confirming {
                SetConfirmView()
            } else {
                liveView
            }
        }
        .sheet(isPresented: $showsMapping) {
            ExercisePicker(title: "Map Once") { manager.beginMapping($0) }
        }
        .confirmationDialog("End workout?", isPresented: $confirmsStop) {
            Button("End & Export", role: .destructive) {
                Task { await manager.stop() }
            }
        }
    }

    private var liveView: some View {
        ScrollView {
            VStack(spacing: 6) {
                Text(manager.exercise)
                    .font(.headline)
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)

                if let name = manager.mappingExercise {
                    Text("Mapping: do one set of \(name)")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                        .multilineTextAlignment(.center)
                }

                HStack(spacing: 10) {
                    VStack(spacing: 0) {
                        Text(manager.reps.count, format: .number)
                            .font(.system(size: 58, weight: .bold, design: .rounded))
                            .contentTransition(.numericText())
                            .animation(.snappy, value: manager.reps.count)
                        Text("REPS").font(.caption2).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity)
                    .accessibilityElement(children: .combine)

                    FailureRing(score: manager.failureScore)
                        .frame(width: 68, height: 68)
                }

                HStack {
                    Text("\(manager.velocity, format: .number.precision(.fractionLength(2))) m/s")
                        .foregroundStyle(.cyan)
                    Spacer()
                    Label {
                        Text(manager.heartRate.map { "\(Int($0))" } ?? "--")
                    } icon: {
                        Image(systemName: "heart.fill").foregroundStyle(.red)
                    }
                    .accessibilityLabel("Heart rate")
                }
                .font(.callout.monospacedDigit())

                if let end = manager.restEndsAt {
                    Button { manager.skipRest() } label: {
                        HStack {
                            Image(systemName: "timer")
                            Text(end, style: .timer).monospacedDigit()
                            Spacer()
                            Text("Skip").font(.caption)
                        }
                    }
                    .tint(.orange)
                }

                Button("Mark Set", systemImage: "checkmark") { manager.markSet() }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)

                Button("Map Once", systemImage: "scope") { showsMapping = true }

                Button("End", systemImage: "stop.fill", role: .destructive) { confirmsStop = true }

                if let message = manager.statusMessage {
                    Text(message).font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
    }
}

struct FailureRing: View {
    let score: Double

    private var color: Color {
        switch score {
        case ..<50: .green
        case ..<80: .yellow
        default: .red
        }
    }

    var body: some View {
        ZStack {
            Circle().stroke(color.opacity(0.2), lineWidth: 8)
            Circle()
                .trim(from: 0, to: score / 100)
                .stroke(color, style: StrokeStyle(lineWidth: 8, lineCap: .round))
                .rotationEffect(.degrees(-90))
            VStack(spacing: -2) {
                Text(Int(score), format: .number)
                    .font(.title3.bold().monospacedDigit())
                Text("FAIL").font(.system(size: 9)).foregroundStyle(.secondary)
            }
        }
        .padding(4)
        .animation(.easeOut, value: score)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Failure score")
        .accessibilityValue("\(Int(score)) of 100")
    }
}

/// Tap one accepts the weight; tap two accepts reps and saves the set.
private struct SetConfirmView: View {
    private enum Step { case weight, reps }

    @Environment(WatchWorkoutManager.self) private var manager
    @State private var step = Step.weight
    @State private var showsPicker = false

    var body: some View {
        @Bindable var manager = manager
        VStack(spacing: 6) {
            Button(manager.exercise) { showsPicker = true }
                .buttonStyle(.plain)
                .font(.headline)
                .foregroundStyle(.cyan)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
                .accessibilityHint("Changes the exercise")

            if step == .weight {
                CrownValue(value: $manager.draftWeight, range: 0...500, step: 1.25, unit: "kg")
            } else {
                CrownValue(value: $manager.draftReps, range: 0...100, step: 1, unit: "reps")
            }

            Button(step == .weight ? "Confirm Weight" : "Save Set") {
                if step == .weight { step = .reps } else { manager.confirmSet() }
            }
            .buttonStyle(.borderedProminent)
            .tint(.green)

            HStack {
                if let end = manager.restEndsAt {
                    Label { Text(end, style: .timer) } icon: { Image(systemName: "timer") }
                        .foregroundStyle(.orange)
                }
                Spacer()
                Button("Discard", role: .destructive) { manager.discardSet() }
                    .buttonStyle(.plain)
                    .foregroundStyle(.red)
            }
            .font(.caption.monospacedDigit())
        }
        .sheet(isPresented: $showsPicker) {
            ExercisePicker(title: "Exercise") { manager.selectExercise($0) }
        }
    }
}

private struct CrownValue: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double
    let unit: String
    @FocusState private var focused: Bool

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Text(value, format: .number.precision(.fractionLength(0...2)))
                .font(.system(size: 42, weight: .bold, design: .rounded))
                .monospacedDigit()
            Text(unit).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .focusable()
        .focused($focused)
        .digitalCrownRotation(
            $value,
            from: range.lowerBound,
            through: range.upperBound,
            by: step,
            sensitivity: .medium,
            isContinuous: false,
            isHapticFeedbackEnabled: true
        )
        .onAppear { focused = true }
    }
}

private struct ExercisePicker: View {
    @Environment(WatchWorkoutManager.self) private var manager
    @Environment(\.dismiss) private var dismiss
    let title: String
    let onSelect: (String) -> Void

    var body: some View {
        NavigationStack {
            List(manager.exerciseNames, id: \.self) { name in
                Button(name) {
                    onSelect(name)
                    dismiss()
                }
            }
            .navigationTitle(title)
        }
    }
}
