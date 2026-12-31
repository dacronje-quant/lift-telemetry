import CoreMotion
import Foundation
import LiftTelemetryKit
import Observation
import UIKit

/// Streams AirPods / headphone motion (`CMHeadphoneMotionManager`) to Sensor Logger-compatible
/// `Headphone.csv` + `Metadata.csv` files on iPhone during an Apple Watch lifting session.
@MainActor
@Observable
final class HeadphoneMotionTracker: NSObject {
    static let shared = HeadphoneMotionTracker()

    var isEnabled = true
    private(set) var isAvailable = false
    private(set) var isConnected = false
    private(set) var isRecording = false
    private(set) var sensorLocation = "default"
    private(set) var sampleCount = 0
    private(set) var lastExportDirectory: URL?
    var statusMessage: String?

    @ObservationIgnored private let manager = CMHeadphoneMotionManager()
    @ObservationIgnored private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        return q
    }()
    @ObservationIgnored private var fileHandle: FileHandle?
    @ObservationIgnored private var buffer = Data()
    @ObservationIgnored private var sessionDir: URL?
    @ObservationIgnored private var startedAt: Date?
    @ObservationIgnored private var originTimestamp: TimeInterval?

    private static let flushThreshold = 32 * 1_024

    override private init() {
        super.init()
        manager.delegate = self
        isAvailable = manager.isDeviceMotionAvailable
    }

    func startRecording(sessionID: String? = nil) {
        guard isEnabled, !isRecording else { return }
        isAvailable = manager.isDeviceMotionAvailable
        guard isAvailable else {
            statusMessage = "AirPods motion unavailable"
            return
        }
        let now = Date.now
        let id = sessionID ?? Self.timestampName(from: now)
        let dir = URL.documentsDirectory
            .appending(path: "Sessions")
            .appending(path: "\(id)_headphone")
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let csvURL = dir.appending(path: "Headphone.csv")
            guard FileManager.default.createFile(atPath: csvURL.path, contents: nil) else {
                statusMessage = "Could not create Headphone.csv"
                return
            }
            let handle = try FileHandle(forWritingTo: csvURL)
            let header = SessionExportWriter.headphoneHeader.joined(separator: ",") + "\n"
            try handle.write(contentsOf: Data(header.utf8))
            fileHandle = handle
            buffer.removeAll(keepingCapacity: true)
            sessionDir = dir
            startedAt = now
            originTimestamp = nil
            sampleCount = 0
            isRecording = true
            statusMessage = nil

            manager.startDeviceMotionUpdates(to: queue) { [weak self] motion, error in
                guard let self else { return }
                if let error {
                    let msg = error.localizedDescription
                    Task { @MainActor in self.statusMessage = msg }
                    return
                }
                guard let motion else { return }
                self.append(motion)
            }
        } catch {
            statusMessage = "AirPods recording failed: \(error.localizedDescription)"
        }
    }

    func stopRecording() {
        guard isRecording else { return }
        manager.stopDeviceMotionUpdates()
        isRecording = false
        let capturedDir = sessionDir
        let capturedStart = startedAt
        let capturedDevice = UIDevice.current.model
        let capturedVersion = UIDevice.current.systemVersion
        let capturedID = UIDevice.current.identifierForVendor?.uuidString ?? "ios"

        queue.addOperation { [weak self] in
            guard let self else { return }
            if !self.buffer.isEmpty, let handle = self.fileHandle {
                try? handle.write(contentsOf: self.buffer)
                self.buffer.removeAll(keepingCapacity: false)
            }
            try? self.fileHandle?.close()
            self.fileHandle = nil

            if let dir = capturedDir, let start = capturedStart {
                let metaURL = dir.appending(path: "Metadata.csv")
                let header = SessionExportWriter.metadataHeader.joined(separator: ",") + "\n"
                let row = [
                    "1",
                    capturedDevice,
                    String(Int64((start.timeIntervalSince1970 * 1_000).rounded())),
                    Self.timestampName(from: start),
                    TimeZone.current.identifier,
                    "ios",
                    Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0.0",
                    capturedID,
                    "Headphone",
                    "40",
                    "false",
                    capturedVersion
                ].joined(separator: ",") + "\n"
                try? Data((header + row).utf8).write(to: metaURL, options: .atomic)
                Task { @MainActor in self.lastExportDirectory = dir }
            }
        }
    }

    nonisolated private func append(_ motion: CMDeviceMotion) {
        guard let start = startedAt, let handle = fileHandle else { return }
        let now = Date.now
        if originTimestamp == nil {
            originTimestamp = motion.timestamp - now.timeIntervalSince(start)
        }
        let elapsed = motion.timestamp - (originTimestamp ?? motion.timestamp)
        let epochNs = Int64(((start.timeIntervalSince1970 + elapsed) * 1_000_000_000).rounded())
        let r = motion.rotationRate
        let g = motion.gravity
        let a = motion.userAcceleration
        let q = motion.attitude.quaternion
        let loc: String
        switch motion.sensorLocation {
        case .headphoneLeft: loc = "left"
        case .headphoneRight: loc = "right"
        default: loc = "default"
        }
        let line = "\(epochNs),\(elapsed),\(r.x),\(r.y),\(r.z),\(g.x),\(g.y),\(g.z),\(a.x),\(a.y),\(a.z),\(q.w),\(q.x),\(q.y),\(q.z),\(loc)\n"
        buffer.append(contentsOf: line.utf8)
        if buffer.count >= Self.flushThreshold {
            try? handle.write(contentsOf: buffer)
            buffer.removeAll(keepingCapacity: true)
        }
        Task { @MainActor in
            self.isConnected = true
            self.sensorLocation = loc
            self.sampleCount += 1
        }
    }

    nonisolated private static func timestampName(from date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return f.string(from: date)
    }
}

extension HeadphoneMotionTracker: CMHeadphoneMotionManagerDelegate {
    nonisolated func headphoneMotionManagerDidConnect(_ manager: CMHeadphoneMotionManager) {
        Task { @MainActor in self.isConnected = true }
    }

    nonisolated func headphoneMotionManagerDidDisconnect(_ manager: CMHeadphoneMotionManager) {
        Task { @MainActor in self.isConnected = false }
    }
}
