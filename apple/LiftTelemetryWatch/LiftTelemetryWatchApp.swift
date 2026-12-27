import LiftTelemetryKit
import SwiftUI
import WatchConnectivity

@main
struct LiftTelemetryWatchApp: App {
    @State private var manager = WatchWorkoutManager.shared

    init() {
        WatchLink.shared.activate()
    }

    var body: some Scene {
        WindowGroup {
            NavigationStack {
                if manager.phase == .idle {
                    WatchStartView()
                } else {
                    WatchActiveWorkoutView()
                }
            }
            .environment(manager)
        }
    }
}

struct WatchStartView: View {
    @Environment(WatchWorkoutManager.self) private var manager

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                Button {
                    Task { await manager.start() }
                } label: {
                    Label("Start Lifting", systemImage: "figure.strengthtraining.traditional")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .disabled(manager.isTransitioning)

                if let url = manager.lastExportURL {
                    ShareLink(item: url) {
                        Label("Share Last Session", systemImage: "square.and.arrow.up")
                    }
                }
                if let message = manager.statusMessage {
                    Text(message)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
            }
        }
        .navigationTitle("LiftTelemetry")
    }
}

/// Watch side of the WatchConnectivity link. Holds no mutable state.
final class WatchLink: NSObject, WCSessionDelegate, @unchecked Sendable {
    static let shared = WatchLink()

    static var profileURL: URL {
        URL.documentsDirectory.appending(path: "profile_bundle.json")
    }

    func activate() {
        guard WCSession.isSupported() else { return }
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    func sendLive(_ message: [String: Any]) {
        let session = WCSession.default
        guard session.activationState == .activated, session.isReachable else { return }
        session.sendMessage(message, replyHandler: nil, errorHandler: nil)
    }

    /// Returns false when the link is not active, so the caller can report it.
    func transferSession(at url: URL) -> Bool {
        guard WCSession.default.activationState == .activated else { return false }
        WCSession.default.transferFile(url, metadata: ["kind": "session"])
        return true
    }

    func session(
        _ session: WCSession,
        activationDidCompleteWith activationState: WCSessionActivationState,
        error: Error?
    ) {}

    func session(_ session: WCSession, didReceiveMessage message: [String: Any]) {
        guard let command = message["command"] as? String else { return }
        Task { @MainActor in
            switch command {
            case "markSet": WatchWorkoutManager.shared.markSet()
            case "stop": await WatchWorkoutManager.shared.stop()
            default: break
            }
        }
    }

    func session(_ session: WCSession, didReceive file: WCSessionFile) {
        guard file.metadata?["kind"] as? String == "profile" else { return }
        // The system deletes the received file on return, so copy it synchronously.
        let result = Result {
            try Data(contentsOf: file.fileURL).write(to: Self.profileURL, options: .atomic)
        }
        Task { @MainActor in
            switch result {
            case .success: WatchWorkoutManager.shared.loadProfile()
            case .failure(let error):
                WatchWorkoutManager.shared.statusMessage = "Profile: \(error.localizedDescription)"
            }
        }
    }
}
