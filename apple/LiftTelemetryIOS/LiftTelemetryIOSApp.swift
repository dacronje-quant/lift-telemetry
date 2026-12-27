import LiftTelemetryKit
import SwiftUI

@main
struct LiftTelemetryIOSApp: App {
    @State private var bridge = WatchConnectivityBridge.shared

    init() {
        WatchConnectivityBridge.shared.activate()
    }

    var body: some Scene {
        WindowGroup {
            TabView {
                DashboardView()
                    .tabItem { Label("Dashboard", systemImage: "chart.xyaxis.line") }
                ActiveWorkoutView()
                    .tabItem { Label("Live", systemImage: "waveform.path.ecg") }
                RecoveryBodyMapView()
                    .tabItem { Label("Recovery", systemImage: "figure.arms.open") }
                SyncExportView()
                    .tabItem { Label("Sync", systemImage: "arrow.triangle.2.circlepath") }
            }
            .environment(bridge)
        }
    }
}
