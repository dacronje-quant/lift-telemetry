import LiftTelemetryKit
import SwiftUI

enum MuscleGroup: String, CaseIterable, Identifiable {
    case chest, shoulders, biceps, triceps, forearms, abs, back, glutes, quads, hamstrings, calves

    var id: String { rawValue }

    static func targets(of exercise: String) -> [MuscleGroup] {
        let name = exercise.lowercased()
        func has(_ terms: String...) -> Bool { terms.contains { name.contains($0) } }

        if has("romanian", "leg curl", "hamstring") { return [.hamstrings, .glutes, .back] }
        if has("deadlift") { return [.back, .glutes, .hamstrings, .forearms] }
        if has("squat", "leg press", "lunge", "leg extension") { return [.quads, .glutes] }
        if has("calf") { return [.calves] }
        if has("overhead", "shoulder", "military") { return [.shoulders, .triceps] }
        if has("lateral", "raise") { return [.shoulders] }
        if has("bench", "chest", "push-up", "fly", "dip") { return [.chest, .triceps, .shoulders] }
        if has("row", "pull-up", "pullup", "chin", "pulldown") { return [.back, .biceps] }
        if has("triceps", "pushdown", "skull") { return [.triceps] }
        if has("curl") { return [.biceps, .forearms] }
        if has("hip thrust", "glute") { return [.glutes, .hamstrings] }
        if has("crunch", "plank", "sit-up") { return [.abs] }
        return []
    }
}

struct RecoveryBodyMapView: View {
    private enum Side: String, CaseIterable { case front = "Front", back = "Back" }

    @Environment(WatchConnectivityBridge.self) private var bridge
    @State private var side = Side.front
    @State private var selected: MuscleGroup?

    var body: some View {
        let readiness = computeReadiness()
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    Picker("Side", selection: $side) {
                        ForEach(Side.allCases, id: \.self) { Text($0.rawValue) }
                    }
                    .pickerStyle(.segmented)

                    bodyMap(readiness)
                        .aspectRatio(0.5, contentMode: .fit)
                        .frame(maxHeight: 440)

                    if let selected {
                        Text("\(selected.rawValue.capitalized): \(Int((readiness[selected] ?? 1) * 100))% ready")
                            .font(.headline)
                    }

                    ForEach(MuscleGroup.allCases.sorted { (readiness[$0] ?? 1) < (readiness[$1] ?? 1) }) { muscle in
                        let value = readiness[muscle] ?? 1
                        LabeledContent(muscle.rawValue.capitalized) {
                            ProgressView(value: value)
                                .tint(color(value))
                                .frame(width: 140)
                            Text(value, format: .percent.precision(.fractionLength(0)))
                                .monospacedDigit()
                                .frame(width: 52, alignment: .trailing)
                        }
                    }

                    Text("Estimated from recent sets and your imported profile. Not medical advice.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("Recovery")
        }
    }

    private func bodyMap(_ readiness: [MuscleGroup: Double]) -> some View {
        GeometryReader { proxy in
            let size = proxy.size
            ZStack {
                ForEach(Array(Self.silhouette.enumerated()), id: \.offset) { _, rect in
                    place(Capsule().fill(.gray.opacity(0.18)), rect, in: size)
                }
                ForEach(Array(regions.enumerated()), id: \.offset) { _, region in
                    let value = readiness[region.muscle] ?? 1
                    place(
                        RoundedRectangle(cornerRadius: 10)
                            .fill(color(value).opacity(0.85))
                            .stroke(selected == region.muscle ? Color.primary : .clear, lineWidth: 2),
                        region.rect,
                        in: size
                    )
                    .onTapGesture { selected = region.muscle }
                    .accessibilityLabel(region.muscle.rawValue)
                    .accessibilityValue("\(Int(value * 100)) percent ready")
                    .accessibilityAddTraits(.isButton)
                }
            }
        }
    }

    private func place(_ view: some View, _ rect: CGRect, in size: CGSize) -> some View {
        view
            .frame(width: rect.width * size.width, height: rect.height * size.height)
            .position(x: rect.midX * size.width, y: rect.midY * size.height)
    }

    private func color(_ value: Double) -> Color {
        Color(hue: 0.33 * min(max(value, 0), 1), saturation: 0.75, brightness: 0.85)
    }

    /// Each set adds fatigue scaled by effort, decaying with a 36-hour time constant.
    private func computeReadiness() -> [MuscleGroup: Double] {
        var fatigue: [MuscleGroup: Double] = [:]
        for set in bridge.sessions.flatMap(\.record.sets) {
            let hours = max(Date.now.timeIntervalSince(set.endedAt) / 3_600, 0)
            guard hours < 168 else { continue }
            let load = (0.06 + 0.10 * set.failureScore / 100) * exp(-hours / 36)
            for (index, muscle) in MuscleGroup.targets(of: set.exercise).enumerated() {
                fatigue[muscle, default: 0] += index == 0 ? load : load * 0.5
            }
        }
        let imported = Dictionary(
            (bridge.profile?.recovery ?? [:]).map { ($0.key.lowercased(), $0.value) },
            uniquingKeysWith: min
        )
        return Dictionary(uniqueKeysWithValues: MuscleGroup.allCases.map { muscle in
            let local = 1 - (fatigue[muscle] ?? 0)
            return (muscle, min(max(min(local, imported[muscle.rawValue] ?? 1), 0), 1))
        })
    }

    // MARK: Normalized geometry

    private struct Region {
        let muscle: MuscleGroup
        let rect: CGRect
    }

    private static func box(_ x: Double, _ y: Double, _ w: Double, _ h: Double) -> CGRect {
        CGRect(x: x, y: y, width: w, height: h)
    }

    private static func pair(_ muscle: MuscleGroup, _ rect: CGRect) -> [Region] {
        [
            Region(muscle: muscle, rect: rect),
            Region(muscle: muscle, rect: box(1 - rect.maxX, rect.minY, rect.width, rect.height)),
        ]
    }

    private static let silhouette = [
        box(0.40, 0.00, 0.20, 0.12), box(0.26, 0.14, 0.48, 0.38),
        box(0.09, 0.16, 0.16, 0.38), box(0.75, 0.16, 0.16, 0.38),
        box(0.27, 0.46, 0.22, 0.52), box(0.51, 0.46, 0.22, 0.52),
    ]

    private static let front: [Region] =
        pair(.shoulders, box(0.13, 0.15, 0.15, 0.08))
        + pair(.chest, box(0.30, 0.17, 0.19, 0.10))
        + pair(.biceps, box(0.11, 0.24, 0.12, 0.11))
        + pair(.forearms, box(0.10, 0.37, 0.11, 0.13))
        + [Region(muscle: .abs, rect: box(0.37, 0.29, 0.26, 0.17))]
        + pair(.quads, box(0.29, 0.52, 0.18, 0.21))
        + pair(.calves, box(0.31, 0.77, 0.13, 0.15))

    private static let rear: [Region] =
        pair(.shoulders, box(0.13, 0.15, 0.15, 0.08))
        + [Region(muscle: .back, rect: box(0.30, 0.16, 0.40, 0.25))]
        + pair(.triceps, box(0.11, 0.24, 0.12, 0.11))
        + pair(.forearms, box(0.10, 0.37, 0.11, 0.13))
        + pair(.glutes, box(0.30, 0.43, 0.19, 0.10))
        + pair(.hamstrings, box(0.29, 0.55, 0.18, 0.19))
        + pair(.calves, box(0.30, 0.77, 0.15, 0.15))

    private var regions: [Region] { side == .front ? Self.front : Self.rear }
}
