import Charts
import LiftTelemetryKit
import SwiftUI

struct ActiveWorkoutView: View {
    @Environment(WatchConnectivityBridge.self) private var bridge
    @State private var airpods = HeadphoneMotionTracker.shared
    @State private var confirmsStop = false

    var body: some View {
        NavigationStack {
            Group {
                if let live = bridge.live, live.phase != "idle" {
                    liveContent(live)
                } else {
                    ContentUnavailableView(
                        "No Active Workout",
                        systemImage: "applewatch.radiowaves.left.and.right",
                        description: Text("Start lifting on Apple Watch to follow along live.")
                    )
                }
            }
            .navigationTitle("Live")
            .toolbar {
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        airpods.isEnabled.toggle()
                        if !airpods.isEnabled {
                            airpods.stopRecording()
                        } else if let live = bridge.live, live.phase != "idle" {
                            airpods.startRecording()
                        }
                    } label: {
                        Image(systemName: airpods.isEnabled ? "airpodspro" : "airpodspro.chargingcase.wireless")
                            .foregroundStyle(
                                airpods.isRecording ? .teal : (airpods.isEnabled && airpods.isConnected ? .green : .secondary)
                            )
                    }
                    .accessibilityLabel(
                        airpods.isRecording
                            ? "AirPods recording"
                            : (airpods.isEnabled ? "AirPods tracking enabled" : "AirPods tracking disabled")
                    )

                    Image(systemName: bridge.isReachable ? "applewatch" : "applewatch.slash")
                        .foregroundStyle(bridge.isReachable ? .green : .secondary)
                        .accessibilityLabel(bridge.isReachable ? "Watch connected" : "Watch not reachable")
                }
            }
            .confirmationDialog("End workout?", isPresented: $confirmsStop) {
                Button("End Workout", role: .destructive) { bridge.send(command: "stop") }
            }
        }
    }

    private func liveContent(_ live: LiveWorkoutState) -> some View {
        ScrollView {
            VStack(spacing: 20) {
                Text(live.exercise).font(.title2.bold())

                HStack {
                    VStack {
                        Text(live.reps, format: .number)
                            .font(.system(size: 96, weight: .bold, design: .rounded))
                            .contentTransition(.numericText())
                            .animation(.snappy, value: live.reps)
                        Text("REPS").foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity)

                    Gauge(value: live.failureScore, in: 0...100) {
                        Text("Fail")
                    } currentValueLabel: {
                        Text(Int(live.failureScore), format: .number)
                    }
                    .gaugeStyle(.accessoryCircular)
                    .tint(Gradient(colors: [.green, .yellow, .red]))
                    .scaleEffect(1.8)
                    .frame(maxWidth: .infinity)
                    .accessibilityLabel("Failure score")
                }

                HStack {
                    metric("Velocity", "\(live.velocity.formatted(.number.precision(.fractionLength(2)))) m/s")
                    metric("Heart Rate", live.heartRate.map { "\(Int($0)) BPM" } ?? "--")
                    metric("Sets", "\(live.completedSets)")
                }

                Chart(Array(bridge.velocityTrace.enumerated()), id: \.offset) { index, value in
                    LineMark(x: .value("Sample", index), y: .value("m/s", value))
                        .foregroundStyle(.cyan)
                }
                .chartXAxis(.hidden)
                .frame(height: 160)

                if let end = live.restEndsAt {
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        let remaining = max(Int(end.timeIntervalSince(context.date).rounded()), 0)
                        Label(
                            remaining > 0
                                ? "Rest \(Duration.seconds(remaining).formatted(.time(pattern: .minuteSecond)))"
                                : "Rest complete",
                            systemImage: "timer"
                        )
                        .font(.title3.monospacedDigit())
                        .foregroundStyle(.orange)
                    }
                }

                HStack {
                    Button(live.phase == "confirming" ? "Confirm Set" : "Mark Set") {
                        bridge.send(command: "markSet")
                    }
                    .buttonStyle(.borderedProminent)
                    Button("End", role: .destructive) { confirmsStop = true }
                        .buttonStyle(.bordered)
                }
                .controlSize(.large)
                .disabled(!bridge.isReachable)

                if !bridge.isReachable {
                    Text("Watch not reachable. Last update \(live.receivedAt.formatted(date: .omitted, time: .standard)).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding()
        }
    }

    private func metric(_ title: String, _ value: String) -> some View {
        VStack {
            Text(value).font(.headline.monospacedDigit())
            Text(title).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}
