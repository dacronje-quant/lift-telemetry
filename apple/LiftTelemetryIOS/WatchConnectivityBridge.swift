import Foundation
import LiftTelemetryKit
import Observation
import WatchConnectivity

// MARK: - Models (mirror the watch session export)

struct RepRecord: Codable, Sendable {
    var timestamp: Date
    var meanVelocity: Double
    var peakVelocity: Double
    var romMeters: Double
    var durationSeconds: Double
}

struct SetRecord: Codable, Sendable, Identifiable {
    var id: UUID
    var exercise: String
    var weightKg: Double
    var reps: Int
    var detectedReps: [RepRecord]
    var failureScore: Double
    var heartRate: Double?
    var startedAt: Date
    var endedAt: Date

    var volume: Double { weightKg * Double(reps) }
    var bestVelocity: Double? { detectedReps.map(\.meanVelocity).max() }
}

struct SessionRecord: Codable, Sendable, Identifiable {
    var id: UUID
    var startedAt: Date
    var endedAt: Date?
    var sets: [SetRecord]

    var volume: Double { sets.reduce(0) { $0 + $1.volume } }
}

struct StoredSession: Identifiable, Sendable {
    let url: URL
    let record: SessionRecord
    var id: UUID { record.id }
}

/// Expected subset of profile_bundle.json. Unknown keys are ignored.
struct PhoneProfile: Decodable, Sendable {
    struct Exercise: Decodable, Sendable { var name: String }

    var exercises: [Exercise]?
    /// Muscle name to readiness, 0 (fatigued) through 1 (recovered).
    var recovery: [String: Double]?
}

struct LiveWorkoutState: Sendable {
    var phase: String
    var exercise: String
    var reps: Int
    var velocity: Double
    var failureScore: Double
    var completedSets: Int
    var heartRate: Double?
    var restEndsAt: Date?
    var receivedAt = Date.now

    init?(message: [String: Any]) {
        guard message["kind"] as? String == "live",
              let phase = message["phase"] as? String else { return nil }
        self.phase = phase
        exercise = message["exercise"] as? String ?? "Unknown"
        reps = message["reps"] as? Int ?? 0
        velocity = message["velocity"] as? Double ?? 0
        failureScore = message["failureScore"] as? Double ?? 0
        completedSets = message["completedSets"] as? Int ?? 0
        heartRate = message["heartRate"] as? Double
        restEndsAt = message["restEndsAt"] as? Date
    }
}

// MARK: - Bridge

@MainActor
@Observable
final class WatchConnectivityBridge: NSObject {
    static let shared = WatchConnectivityBridge()

    private(set) var live: LiveWorkoutState?
    private(set) var velocityTrace: [Double] = []
    private(set) var sessions: [StoredSession] = []
    private(set) var profile: PhoneProfile?
    private(set) var isReachable = false
    private(set) var isWatchAppInstalled = false
    var statusMessage: String?

    nonisolated private static var sessionsDirectory: URL {
        URL.documentsDirectory.appending(path: "Sessions")
    }

    nonisolated private static var profileURL: URL {
        URL.documentsDirectory.appending(path: "profile_bundle.json")
    }

    nonisolated private static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }

    override private init() {
        super.init()
        if let data = try? Data(contentsOf: Self.profileURL) {
            profile = try? Self.makeDecoder().decode(PhoneProfile.self, from: data)
        }
        reloadSessions()
    }

    func activate() {
        guard WCSession.isSupported() else { return }
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    func reloadSessions() {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: Self.sessionsDirectory, includingPropertiesForKeys: nil
        )) ?? []
        let decoder = Self.makeDecoder()
        sessions = files
            .filter { $0.pathExtension == "json" }
            .compactMap { url in
                guard let data = try? Data(contentsOf: url),
                      let record = try? decoder.decode(SessionRecord.self, from: data) else { return nil }
                return StoredSession(url: url, record: record)
            }
            .sorted { $0.record.startedAt > $1.record.startedAt }
    }

    func importProfile(from url: URL) throws {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let data = try Data(contentsOf: url)
        let decoded = try Self.makeDecoder().decode(PhoneProfile.self, from: data)
        try data.write(to: Self.profileURL, options: .atomic)
        profile = decoded
        pushProfile()
    }

    func pushProfile() {
        let session = WCSession.default
        guard FileManager.default.fileExists(atPath: Self.profileURL.path) else {
            statusMessage = "Import a profile first"
            return
        }
        guard session.activationState == .activated, session.isWatchAppInstalled else {
            statusMessage = "Profile saved. Watch app is not available."
            return
        }
        session.transferFile(Self.profileURL, metadata: ["kind": "profile"])
        statusMessage = "Profile queued for Watch"
    }

    func send(command: String) {
        guard WCSession.default.isReachable else {
            statusMessage = "Watch is not reachable"
            return
        }
        WCSession.default.sendMessage(["command": command], replyHandler: nil) { error in
            let message = error.localizedDescription
            Task { @MainActor in WatchConnectivityBridge.shared.statusMessage = message }
        }
    }

    private func receive(_ state: LiveWorkoutState) {
        let wasActive = live != nil && live?.phase != "idle"
        live = state
        if state.phase == "idle" {
            velocityTrace = []
            if wasActive {
                HeadphoneMotionTracker.shared.stopRecording()
            }
        } else {
            if !wasActive {
                HeadphoneMotionTracker.shared.startRecording()
            }
            velocityTrace = Array((velocityTrace + [state.velocity]).suffix(60))
        }
    }

    nonisolated private func refreshStatus(_ session: WCSession) {
        let reachable = session.isReachable
        let installed = session.isWatchAppInstalled
        Task { @MainActor in
            self.isReachable = reachable
            self.isWatchAppInstalled = installed
        }
    }
}

extension WatchConnectivityBridge: WCSessionDelegate {
    nonisolated func session(
        _ session: WCSession,
        activationDidCompleteWith activationState: WCSessionActivationState,
        error: Error?
    ) {
        refreshStatus(session)
        if let message = error?.localizedDescription {
            Task { @MainActor in self.statusMessage = message }
        }
    }

    nonisolated func sessionDidBecomeInactive(_ session: WCSession) {}

    nonisolated func sessionDidDeactivate(_ session: WCSession) {
        session.activate()
    }

    nonisolated func sessionReachabilityDidChange(_ session: WCSession) {
        refreshStatus(session)
    }

    nonisolated func sessionWatchStateDidChange(_ session: WCSession) {
        refreshStatus(session)
    }

    nonisolated func session(_ session: WCSession, didReceiveMessage message: [String: Any]) {
        guard let state = LiveWorkoutState(message: message) else { return }
        Task { @MainActor in self.receive(state) }
    }

    nonisolated func session(_ session: WCSession, didReceive file: WCSessionFile) {
        guard file.metadata?["kind"] as? String == "session" else { return }
        // The system deletes the received file on return, so copy it synchronously.
        let status: String
        do {
            try FileManager.default.createDirectory(
                at: Self.sessionsDirectory, withIntermediateDirectories: true
            )
            let destination = Self.sessionsDirectory.appending(path: file.fileURL.lastPathComponent)
            try Data(contentsOf: file.fileURL).write(to: destination, options: .atomic)
            status = "Session received from Watch"
        } catch {
            status = "Receive failed: \(error.localizedDescription)"
        }
        Task { @MainActor in
            self.statusMessage = status
            self.reloadSessions()
        }
    }

    nonisolated func session(
        _ session: WCSession,
        didFinish fileTransfer: WCSessionFileTransfer,
        error: Error?
    ) {
        let status = error.map { "Transfer failed: \($0.localizedDescription)" } ?? "Profile sent to Watch"
        Task { @MainActor in self.statusMessage = status }
    }
}
