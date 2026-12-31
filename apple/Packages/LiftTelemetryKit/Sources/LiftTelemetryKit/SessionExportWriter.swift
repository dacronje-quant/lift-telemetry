import Foundation

public struct RecordingMetadata: Sendable {
    public var deviceName: String
    public var deviceID: String
    public var platform: String
    public var platformVersion: String
    public var appVersion: String
    public var sampleRateHz: Double
    public var timeZone: TimeZone

    public init(
        deviceName: String,
        deviceID: String,
        platform: String = "watchos",
        platformVersion: String,
        appVersion: String,
        sampleRateHz: Double = 100,
        timeZone: TimeZone = .current
    ) {
        self.deviceName = deviceName
        self.deviceID = deviceID
        self.platform = platform
        self.platformVersion = platformVersion
        self.appVersion = appVersion
        self.sampleRateHz = sampleRateHz
        self.timeZone = timeZone
    }
}

public enum SessionExportError: Error, LocalizedError {
    case alreadyFinished
    case cannotCreateFile(URL)
    case invalidSampleRate

    public var errorDescription: String? {
        switch self {
        case .alreadyFinished: return "This session export has already been closed."
        case .cannotCreateFile(let url): return "Could not create \(url.lastPathComponent)."
        case .invalidSampleRate: return "The recording sample rate must be positive."
        }
    }
}

/// Streams sensor rows to disk. Use each instance from a single serial queue or actor.
public final class SessionExportWriter {
    public static let motionHeader = [
        "time", "seconds_elapsed",
        "rotationRateX", "rotationRateY", "rotationRateZ",
        "gravityX", "gravityY", "gravityZ",
        "accelerationX", "accelerationY", "accelerationZ",
        "quaternionW", "quaternionX", "quaternionY", "quaternionZ"
    ]
    public static let headphoneHeader = motionHeader + ["devicelocation"]
    public static let heartRateHeader = ["time", "seconds_elapsed", "bpm"]
    public static let metadataHeader = [
        "version", "device name", "recording epoch time", "recording time",
        "recording timezone", "platform", "appVersion", "device id", "sensors",
        "sampleRateMs", "standardisation", "platform version"
    ]

    public let directory: URL
    private let startedAt: Date
    private let originTimestamp: TimeInterval
    private let metadata: RecordingMetadata
    private let motion: CSVFile
    private let heartRate: CSVFile
    private var headphone: CSVFile?
    private var headphoneOriginTimestamp: TimeInterval?
    private var isFinished = false

    /// - Parameters:
    ///   - directory: Dedicated session folder. Existing sensor files are replaced.
    ///   - startedAt: Wall-clock recording start.
    ///   - originTimestamp: Motion-clock value corresponding to `startedAt`.
    public init(
        directory: URL,
        startedAt: Date,
        originTimestamp: TimeInterval,
        metadata: RecordingMetadata
    ) throws {
        guard metadata.sampleRateHz.isFinite, metadata.sampleRateHz > 0 else {
            throw SessionExportError.invalidSampleRate
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        self.directory = directory
        self.startedAt = startedAt
        self.originTimestamp = originTimestamp
        self.metadata = metadata
        motion = try CSVFile(
            url: directory.appendingPathComponent("WristMotion.csv"), header: Self.motionHeader
        )
        heartRate = try CSVFile(
            url: directory.appendingPathComponent("HeartRate.csv"), header: Self.heartRateHeader
        )
    }

    public func append(_ sample: MotionSample) throws {
        guard !isFinished else { throw SessionExportError.alreadyFinished }
        let elapsed = sample.timestamp - originTimestamp
        let rotation = sample.rotationRate
        let gravity = sample.gravity
        let acceleration = sample.userAcceleration
        let quaternion = sample.quaternion
        let values = [
            elapsed,
            rotation.x, rotation.y, rotation.z,
            gravity.x, gravity.y, gravity.z,
            acceleration.x, acceleration.y, acceleration.z,
            quaternion.w, quaternion.x, quaternion.y, quaternion.z
        ]
        guard values.allSatisfy(\.isFinite) else { return }
        try motion.append([epochNanoseconds(elapsed)] + values.map { String($0) })
    }

    public func append(_ sample: HeartRateSample) throws {
        guard !isFinished else { throw SessionExportError.alreadyFinished }
        let elapsed = sample.date.timeIntervalSince(startedAt)
        guard elapsed.isFinite, sample.bpm.isFinite, sample.bpm > 0 else { return }
        try heartRate.append([epochNanoseconds(elapsed), String(elapsed), String(sample.bpm)])
    }

    public func append(_ sample: HeadphoneMotionSample, at date: Date = .now) throws {
        guard !isFinished else { throw SessionExportError.alreadyFinished }
        if headphone == nil {
            headphone = try CSVFile(
                url: directory.appendingPathComponent("Headphone.csv"),
                header: Self.headphoneHeader
            )
            headphoneOriginTimestamp = sample.timestamp - date.timeIntervalSince(startedAt)
        }
        let elapsed = sample.timestamp - (headphoneOriginTimestamp ?? originTimestamp)
        let rotation = sample.rotationRate
        let gravity = sample.gravity
        let acceleration = sample.userAcceleration
        let quaternion = sample.quaternion
        let values = [
            elapsed,
            rotation.x, rotation.y, rotation.z,
            gravity.x, gravity.y, gravity.z,
            acceleration.x, acceleration.y, acceleration.z,
            quaternion.w, quaternion.x, quaternion.y, quaternion.z
        ]
        guard values.allSatisfy(\.isFinite) else { return }
        try headphone?.append([epochNanoseconds(elapsed)] + values.map { String($0) } + [sample.sensorLocation])
    }

    /// Persists buffered rows without ending the recording.
    public func flush() throws {
        guard !isFinished else { throw SessionExportError.alreadyFinished }
        try motion.flush()
        try heartRate.flush()
        try headphone?.flush()
    }

    /// Writes metadata and the log, closes sensor files, and returns all written URLs.
    @discardableResult
    public func finish(log: SessionLog) throws -> [URL] {
        try flush()

        let metadataURL = directory.appendingPathComponent("Metadata.csv")
        let content = CSVFile.line(Self.metadataHeader) + CSVFile.line(metadataRow())
        try Data(content.utf8).write(to: metadataURL, options: .atomic)

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let logURL = directory.appendingPathComponent("log.json")
        try encoder.encode(log).write(to: logURL, options: .atomic)

        isFinished = true
        try motion.close()
        try heartRate.close()
        try headphone?.close()
        var urls = [motion.url, heartRate.url, metadataURL, logURL]
        if let headphone { urls.append(headphone.url) }
        return urls
    }

    private func epochNanoseconds(_ elapsed: TimeInterval) -> String {
        let nanoseconds = (startedAt.timeIntervalSince1970 + elapsed) * 1_000_000_000
        return String(Int64(nanoseconds.rounded()))
    }

    private func metadataRow() -> [String] {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = metadata.timeZone
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let sensors = headphone == nil ? "WristMotion|HeartRate" : "WristMotion|HeartRate|Headphone"
        return [
            "1",
            metadata.deviceName,
            String(Int64((startedAt.timeIntervalSince1970 * 1_000).rounded())),
            formatter.string(from: startedAt),
            metadata.timeZone.identifier,
            metadata.platform,
            metadata.appVersion,
            metadata.deviceID,
            sensors,
            String(1_000 / metadata.sampleRateHz),
            "false",
            metadata.platformVersion
        ]
    }
}

private final class CSVFile {
    let url: URL
    private let handle: FileHandle
    private var buffer = Data()
    private static let flushThreshold = 64 * 1_024

    init(url: URL, header: [String]) throws {
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw SessionExportError.cannotCreateFile(url)
        }
        self.url = url
        handle = try FileHandle(forWritingTo: url)
        try handle.write(contentsOf: Data(Self.line(header).utf8))
    }

    deinit {
        try? handle.close()
    }

    func append(_ fields: [String]) throws {
        buffer.append(contentsOf: Self.line(fields).utf8)
        if buffer.count >= Self.flushThreshold { try flush() }
    }

    func flush() throws {
        guard !buffer.isEmpty else { return }
        try handle.write(contentsOf: buffer)
        buffer.removeAll(keepingCapacity: true)
    }

    func close() throws {
        try flush()
        try handle.close()
    }

    static func line(_ fields: [String]) -> String {
        fields.map(escape).joined(separator: ",") + "\n"
    }

    private static func escape(_ field: String) -> String {
        let needsQuotes = field.unicodeScalars.contains {
            $0 == "," || $0 == "\"" || $0 == "\n" || $0 == "\r"
        }
        guard needsQuotes else { return field }
        return "\"" + field.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
}
