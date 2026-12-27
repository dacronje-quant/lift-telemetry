import Charts
import LiftTelemetryKit
import SwiftUI

struct DashboardView: View {
    @Environment(WatchConnectivityBridge.self) private var bridge
    @State private var selectedExercise: String?

    private var allSets: [SetRecord] { bridge.sessions.flatMap(\.record.sets) }
    private var exercises: [String] { Set(allSets.map(\.exercise)).sorted() }
    private var exercise: String? { selectedExercise ?? exercises.first }

    private var weekSessions: [SessionRecord] {
        let cutoff = Date.now.addingTimeInterval(-7 * 86_400)
        return bridge.sessions.map(\.record).filter { $0.startedAt >= cutoff }
    }

    var body: some View {
        NavigationStack {
            Group {
                if bridge.sessions.isEmpty {
                    ContentUnavailableView(
                        "No Sessions Yet",
                        systemImage: "applewatch",
                        description: Text("Finish a workout on Apple Watch to see it here.")
                    )
                } else {
                    dashboard
                }
            }
            .navigationTitle("Dashboard")
            .navigationDestination(for: UUID.self) { id in
                if let session = bridge.sessions.first(where: { $0.id == id }) {
                    SessionDetailView(session: session.record)
                }
            }
        }
    }

    private var dashboard: some View {
        List {
            Section("Last 7 Days") {
                HStack {
                    metric("Sessions", "\(weekSessions.count)")
                    metric("Sets", "\(weekSessions.reduce(0) { $0 + $1.sets.count })")
                    metric("Volume", "\(Int(weekSessions.reduce(0) { $0 + $1.volume })) kg")
                }
            }

            Section("Session Volume") {
                Chart(bridge.sessions.prefix(20)) { session in
                    BarMark(
                        x: .value("Date", session.record.startedAt, unit: .day),
                        y: .value("Volume (kg)", session.record.volume)
                    )
                    .foregroundStyle(.green.gradient)
                }
                .frame(height: 180)
            }

            Section("Best Rep Velocity") {
                Picker("Exercise", selection: $selectedExercise) {
                    ForEach(exercises, id: \.self) { Text($0).tag(Optional($0)) }
                }
                Chart(allSets.filter { $0.exercise == exercise && $0.bestVelocity != nil }) { set in
                    PointMark(
                        x: .value("Date", set.endedAt),
                        y: .value("m/s", set.bestVelocity ?? 0)
                    )
                    .foregroundStyle(by: .value("Weight", "\(set.weightKg.formatted()) kg"))
                }
                .frame(height: 180)
            }

            Section("Sessions") {
                ForEach(bridge.sessions) { session in
                    NavigationLink(value: session.id) {
                        VStack(alignment: .leading) {
                            Text(session.record.startedAt, format: .dateTime.weekday().month().day().hour().minute())
                            Text("\(session.record.sets.count) sets, \(Int(session.record.volume)) kg")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .refreshable { bridge.reloadSessions() }
        .onAppear { if selectedExercise == nil { selectedExercise = exercises.first } }
    }

    private func metric(_ title: String, _ value: String) -> some View {
        VStack {
            Text(value).font(.title3.bold().monospacedDigit())
            Text(title).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}

private struct SessionDetailView: View {
    let session: SessionRecord

    var body: some View {
        List(session.sets) { set in
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(set.exercise).font(.headline)
                    Spacer()
                    Text("\(set.weightKg.formatted()) kg × \(set.reps)").monospacedDigit()
                }
                if !set.detectedReps.isEmpty {
                    Chart(Array(set.detectedReps.enumerated()), id: \.offset) { index, rep in
                        BarMark(
                            x: .value("Rep", "\(index + 1)"),
                            y: .value("m/s", rep.meanVelocity)
                        )
                        .foregroundStyle(.cyan)
                    }
                    .frame(height: 100)
                }
                HStack {
                    Text("Failure score \(Int(set.failureScore))")
                    Spacer()
                    if let bpm = set.heartRate { Label("\(Int(bpm)) BPM", systemImage: "heart.fill") }
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            .padding(.vertical, 4)
        }
        .navigationTitle(session.startedAt.formatted(date: .abbreviated, time: .shortened))
        .navigationBarTitleDisplayMode(.inline)
    }
}
