import CoreMotion
import Foundation
@preconcurrency import HealthKit
import LiftTelemetryKit
import Observation
import WatchKit

// MARK: - Session records

struct RepRecord: Codable, Sendable {
    var timestamp: Date
    var meanVelocity: Double
    var peakVelocity: Double
    var romMeters: Double
    var durationSeconds: Double
}

struct SetRecord: Codable, Sendable, Identifiable {
    var id = UUID()
    var exercise: String
    var weightKg: Double
    var reps: Int
    var detectedReps: [RepRecord]
    var failureScore: Double
    var heartRate: Double?
    var startedAt: Date
    var endedAt: Date
    var isCalibration: Bool
    var motionSignature: [Double]?
}

struct SessionRecord: Codable, Sendable, Identifiable {
    var schemaVersion = 1
    var id = UUID()
    var source = "apple_watch"
    var sampleRateHz = 100.0
    var startedAt: Date
    var endedAt: Date?
    var sets: [SetRecord] = []
}

/// Expected subset of profile_bundle.json. Unknown keys are ignored.
struct WatchProfile: Decodable {
    struct Exercise: Decodable {
        var name: String
        var minimumVelocity: Double?
        var restSeconds: Double?
        var lastWeightKg: Double?
    }

    var exercises: [Exercise]?
}

// MARK: - Engine adapter

/// The only code that touches the VBTSignalEngine API. It assumes this surface:
///   init(sampleRate: Double)
///   func process(timestamp: TimeInterval, verticalAcceleration: Double) -> Rep?   (m/s², up is positive)
///   var currentVelocity: Double                                                 (m/s)
///   func reset()
/// where Rep exposes meanVelocity, peakVelocity, romMeters and duration.
/// If LiftTelemetryKit uses other names, adjust only this type.
private struct SignalEngineAdapter {
    private var engine = VBTSignalEngine(sampleRate: 100)

    var velocity: Double { engine.currentVelocity }

    mutating func process(timestamp: TimeInterval, acceleration: Double) -> RepRecord? {
        guard let rep = engine.process(timestamp: timestamp, verticalAcceleration: acceleration) else {
            return nil
        }
        return RepRecord(
            timestamp: .now,
            meanVelocity: rep.meanVelocity,
            peakVelocity: rep.peakVelocity,
            romMeters: rep.romMeters,
            durationSeconds: rep.duration
        )
    }

    mutating func reset() { engine.reset() }
}

// MARK: - Motion pipeline

struct MotionUpdate: Sendable {
    var velocity: Double
    var rep: RepRecord?
    var signature: [Double]?
}

/// All mutable state is confined to the serial `queue`.
final class MotionPipeline: @unchecked Sendable {
    private static let windowSize = 300
    private let motion = CMMotionManager()
    private let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.qualityOfService = .userInitiated
        return queue
    }()
    private var engine = SignalEngineAdapter()
    private var window: [[Double]] = []
    private var sampleCount = 0

    func start(onUpdate: @escaping @Sendable (MotionUpdate) -> Void) -> Bool {
        guard motion.isDeviceMotionAvailable else { return false }
        reset()
        motion.deviceMotionUpdateInterval = 1.0 / 100.0
        motion.startDeviceMotionUpdates(to: queue) { [weak self] sample, _ in
            guard let self, let sample else { return }
            self.process(sample, onUpdate: onUpdate)
        }
        return true
    }

    func stop() { motion.stopDeviceMotionUpdates() }

    func reset() {
        queue.addOperation { [weak self] in
            self?.engine.reset()
            self?.window.removeAll(keepingCapacity: true)
            self?.sampleCount = 0
        }
    }

    private func process(_ sample: CMDeviceMotion, onUpdate: (MotionUpdate) -> Void) {
        let g = sample.gravity, a = sample.userAcceleration, r = sample.rotationRate
        // Gravity points down, so negate the projection to make upward positive.
        let vertical = -(a.x * g.x + a.y * g.y + a.z * g.z) * 9.80665
        let rep = engine.process(timestamp: sample.timestamp, acceleration: vertical)

        window.append([g.x, g.y, g.z, a.x, a.y, a.z, r.x / 3, r.y / 3, r.z / 3])
        if window.count > Self.windowSize { window.removeFirst() }
        sampleCount += 1

        // Publish every rep, but limit velocity-only updates to 10 Hz.
        if rep != nil || sampleCount.isMultiple(of: 10) {
            onUpdate(MotionUpdate(
                velocity: engine.velocity,
                rep: rep,
                signature: rep == nil ? nil : signature()
            ))
        }
    }

    /// Mean and spread of wrist orientation, plus RMS acceleration and rotation.
    private func signature() -> [Double] {
        let count = Double(max(window.count, 1))
        func mean(_ i: Int) -> Double { window.reduce(0) { $0 + $1[i] } / count }
        func rms(_ i: Int, around center: Double = 0) -> Double {
            (window.reduce(0) { $0 + pow($1[i] - center, 2) } / count).squareRoot()
        }
        let means = (0..<3).map(mean)
        return means + (0..<3).map { rms($0, around: means[$0]) } + (3..<9).map { rms($0) }
    }
}

// MARK: - Workout manager

@MainActor
@Observable
final class WatchWorkoutManager: NSObject {
    static let shared = WatchWorkoutManager()

    enum Phase: String { case idle, lifting, confirming, resting }

    private static let defaultExercises = [
        "Back Squat", "Bench Press", "Deadlift", "Overhead Press", "Barbell Row",
        "Pull-Up", "Romanian Deadlift", "Biceps Curl", "Triceps Pushdown", "Lateral Raise",
    ]
    private static let unknownExercise = "Unmapped Lift"
    private static let setIdleTimeout: TimeInterval = 10
    private static let matchThreshold = 0.6

    private(set) var phase = Phase.idle
    private(set) var isTransitioning = false
    private(set) var exercise = WatchWorkoutManager.unknownExercise
    private(set) var reps: [RepRecord] = []
    private(set) var velocity = 0.0
    private(set) var failureScore = 0.0
    private(set) var heartRate: Double?
    private(set) var restEndsAt: Date?
    private(set) var mappingExercise: String?
    private(set) var completedSets = 0
    private(set) var lastExportURL: URL?
    var draftWeight = 20.0
    var draftReps = 0.0
    var statusMessage: String?

    @ObservationIgnored private let store = HKHealthStore()
    @ObservationIgnored private let pipeline = MotionPipeline()
    @ObservationIgnored private var workout: HKWorkoutSession?
    @ObservationIgnored private var builder: HKLiveWorkoutBuilder?
    @ObservationIgnored private var record: SessionRecord?
    @ObservationIgnored private var signatures: [[Double]] = []
    @ObservationIgnored private var templates: [String: [Double]] = [:]
    @ObservationIgnored private var weights: [String: Double] = [:]
    @ObservationIgnored private var exerciseLocked = false
    @ObservationIgnored private var restTask: Task<Void, Never>?
    @ObservationIgnored private var lastLiveSend = Date.distantPast
    private var profile: WatchProfile?

    var exerciseNames: [String] {
        let names = profile?.exercises?.map(\.name) ?? []
        return names.isEmpty ? Self.defaultExercises : names
    }

    private var templatesURL: URL { URL.documentsDirectory.appending(path: "motion_templates.json") }

    override private init() {
        super.init()
        if let data = try? Data(contentsOf: templatesURL),
           let saved = try? JSONDecoder().decode([String: [Double]].self, from: data) {
            templates = saved
        }
        loadProfile()
    }

    func loadProfile() {
        guard let data = try? Data(contentsOf: WatchLink.profileURL) else { return }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            let loaded = try decoder.decode(WatchProfile.self, from: data)
            profile = loaded
            for item in loaded.exercises ?? [] {
                if let weight = item.lastWeightKg { weights[item.name] = weight }
            }
            statusMessage = "Profile loaded"
        } catch {
            statusMessage = "Profile format not recognized"
        }
    }

    // MARK: Lifecycle

    func start() async {
        guard phase == .idle, !isTransitioning else { return }
        isTransitioning = true
        defer { isTransitioning = false }
        statusMessage = nil

        do {
            try await store.requestAuthorization(
                toShare: [HKObjectType.workoutType()],
                read: [HKQuantityType(.heartRate), HKQuantityType(.activeEnergyBurned)]
            )
            let configuration = HKWorkoutConfiguration()
            configuration.activityType = .traditionalStrengthTraining
            configuration.locationType = .indoor

            let workout = try HKWorkoutSession(healthStore: store, configuration: configuration)
            let builder = workout.associatedWorkoutBuilder()
            builder.dataSource = HKLiveWorkoutDataSource(
                healthStore: store, workoutConfiguration: configuration
            )
            workout.delegate = self
            builder.delegate = self
            self.workout = workout
            self.builder = builder

            let now = Date.now
            workout.startActivity(with: now)
            try await builder.beginCollection(at: now)

            record = SessionRecord(startedAt: now)
            completedSets = 0
            heartRate = nil
            resetSet()
            phase = .lifting

            let motionStarted = pipeline.start { [weak self] update in
                Task { @MainActor in self?.handle(update) }
            }
            if !motionStarted { statusMessage = "Motion unavailable; log sets manually" }
            WKInterfaceDevice.current().play(.start)
        } catch {
            workout?.end()
            workout = nil
            builder = nil
            statusMessage = error.localizedDescription
        }
    }

    func stop() async {
        guard phase != .idle, !isTransitioning else { return }
        isTransitioning = true
        defer { isTransitioning = false }

        if phase != .confirming, !reps.isEmpty { finishSet() }
        if phase == .confirming { confirmSet() }
        pipeline.stop()
        cancelRest()

        let now = Date.now
        record?.endedAt = now
        let url = persist()
        phase = .idle
        if let url {
            lastExportURL = url
            statusMessage = WatchLink.shared.transferSession(at: url)
                ? "Session queued for iPhone"
                : "Session saved; iPhone link inactive"
        }

        workout?.stopActivity(with: now)
        do {
            try await builder?.endCollection(at: now)
            _ = try await builder?.finishWorkout()
        } catch {
            statusMessage = "Session saved, Health error: \(error.localizedDescription)"
        }
        workout?.end()
        workout = nil
        builder = nil
        record = nil
        WKInterfaceDevice.current().play(.stop)
        sendLive(force: true)
    }

    // MARK: Sets

    /// First call ends the set; a second call confirms the drafted values.
    func markSet() {
        switch phase {
        case .idle: break
        case .confirming: confirmSet()
        case .lifting, .resting: finishSet()
        }
    }

    func confirmSet() {
        guard phase == .confirming else { return }
        let signature = averageSignature()
        let ended = reps.last?.timestamp ?? .now
        let started = reps.first.map { $0.timestamp.addingTimeInterval(-$0.durationSeconds) } ?? ended

        if let mapped = mappingExercise {
            if let signature {
                templates[mapped] = signature
                saveTemplates()
            } else {
                statusMessage = "No reps detected; \(mapped) was not mapped"
            }
        }
        record?.sets.append(SetRecord(
            exercise: exercise,
            weightKg: draftWeight,
            reps: Int(draftReps),
            detectedReps: reps,
            failureScore: failureScore,
            heartRate: heartRate,
            startedAt: started,
            endedAt: ended,
            isCalibration: mappingExercise != nil,
            motionSignature: signature
        ))
        completedSets += 1
        weights[exercise] = draftWeight
        mappingExercise = nil
        persist()
        resetSet()
        phase = restEndsAt == nil ? .lifting : .resting
        WKInterfaceDevice.current().play(.success)
        sendLive(force: true)
    }

    func discardSet() {
        guard phase == .confirming else { return }
        cancelRest()
        mappingExercise = nil
        resetSet()
        phase = .lifting
    }

    func beginMapping(_ name: String) {
        guard phase == .lifting || phase == .resting else { return }
        cancelRest()
        resetSet()
        mappingExercise = name
        exercise = name
        exerciseLocked = true
        phase = .lifting
        statusMessage = nil
        WKInterfaceDevice.current().play(.start)
    }

    func selectExercise(_ name: String) {
        exercise = name
        exerciseLocked = true
        if let weight = weights[name] { draftWeight = weight }
    }

    func skipRest() {
        cancelRest()
        if phase == .resting { phase = .lifting }
    }

    private func finishSet() {
        draftReps = Double(reps.count)
        if let weight = weights[exercise] { draftWeight = weight }
        velocity = 0
        phase = .confirming
        startRest(from: reps.last?.timestamp ?? .now)
        WKInterfaceDevice.current().play(.click)
        sendLive(force: true)
    }

    private func resetSet() {
        reps = []
        signatures = []
        velocity = 0
        failureScore = 0
        exerciseLocked = false
        pipeline.reset()
    }

    private func handle(_ update: MotionUpdate) {
        guard phase == .lifting || phase == .resting else { return }
        velocity = update.velocity

        if let rep = update.rep {
            reps.append(rep)
            if let signature = update.signature { signatures.append(signature) }
            if !exerciseLocked { detectExercise() }
            failureScore = computeFailureScore()
            // One stray movement must not cancel the rest timer.
            if phase == .resting, reps.count >= 2 {
                cancelRest()
                phase = .lifting
            }
        } else if let last = reps.last,
                  Date.now.timeIntervalSince(last.timestamp) > Self.setIdleTimeout {
            if phase == .resting { resetSet() } else { finishSet() }
        }
        sendLive(force: update.rep != nil)
    }

    /// Heuristic: position of the latest rep between the set's fastest rep (0)
    /// and the exercise's minimum velocity threshold (100).
    private func computeFailureScore() -> Double {
        guard let last = reps.last?.meanVelocity,
              let best = reps.map(\.meanVelocity).max() else { return 0 }
        let minimum = profileEntry?.minimumVelocity ?? 0.2
        guard best > minimum else { return 100 }
        return min(max((best - last) / (best - minimum), 0), 1) * 100
    }

    private var profileEntry: WatchProfile.Exercise? {
        profile?.exercises?.first { $0.name == exercise }
    }

    // MARK: Exercise matching

    private func averageSignature() -> [Double]? {
        guard let first = signatures.first else { return nil }
        return first.indices.map { i in
            signatures.reduce(0) { $0 + $1[i] } / Double(signatures.count)
        }
    }

    private func detectExercise() {
        guard let signature = averageSignature() else { return }
        let match = templates
            .filter { $0.value.count == signature.count }
            .map { name, template in
                (name, zip(signature, template).reduce(0) { $0 + pow($1.0 - $1.1, 2) }.squareRoot())
            }
            .min { $0.1 < $1.1 }
        if let match, match.1 < Self.matchThreshold {
            exercise = match.0
        } else {
            exercise = Self.unknownExercise
        }
    }

    private func saveTemplates() {
        do {
            try JSONEncoder().encode(templates).write(to: templatesURL, options: .atomic)
            statusMessage = "Mapped \(exercise)"
        } catch {
            statusMessage = "Mapping not saved: \(error.localizedDescription)"
        }
    }

    // MARK: Rest

    private func startRest(from date: Date) {
        cancelRest()
        let end = date.addingTimeInterval(profileEntry?.restSeconds ?? 120)
        guard end > .now else { return }
        restEndsAt = end
        restTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(end.timeIntervalSinceNow))
            guard !Task.isCancelled, let self else { return }
            self.restEndsAt = nil
            if self.phase == .resting { self.phase = .lifting }
            WKInterfaceDevice.current().play(.notification)
            self.sendLive(force: true)
        }
    }

    private func cancelRest() {
        restTask?.cancel()
        restTask = nil
        restEndsAt = nil
    }

    // MARK: Export

    @discardableResult
    private func persist() -> URL? {
        guard let record else { return nil }
        do {
            let directory = URL.documentsDirectory.appending(path: "Sessions")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.keyEncodingStrategy = .convertToSnakeCase
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = [.sortedKeys]
            let url = directory.appending(path: "\(record.id.uuidString).json")
            try encoder.encode(record).write(to: url, options: .atomic)
            return url
        } catch {
            statusMessage = "Save failed: \(error.localizedDescription)"
            return nil
        }
    }

    private func sendLive(force: Bool = false) {
        guard force || Date.now.timeIntervalSince(lastLiveSend) >= 0.5 else { return }
        lastLiveSend = .now
        var message: [String: Any] = [
            "kind": "live",
            "phase": phase.rawValue,
            "exercise": exercise,
            "reps": reps.count,
            "velocity": velocity,
            "failureScore": failureScore,
            "completedSets": completedSets,
        ]
        if let heartRate { message["heartRate"] = heartRate }
        if let restEndsAt { message["restEndsAt"] = restEndsAt }
        WatchLink.shared.sendLive(message)
    }
}

// MARK: - HealthKit delegates

extension WatchWorkoutManager: HKWorkoutSessionDelegate, HKLiveWorkoutBuilderDelegate {
    nonisolated func workoutSession(
        _ workoutSession: HKWorkoutSession,
        didChangeTo toState: HKWorkoutSessionState,
        from fromState: HKWorkoutSessionState,
        date: Date
    ) {
        guard toState == .ended else { return }
        Task { @MainActor in await self.stop() }
    }

    nonisolated func workoutSession(_ workoutSession: HKWorkoutSession, didFailWithError error: Error) {
        let message = error.localizedDescription
        Task { @MainActor in
            await self.stop()
            self.statusMessage = "Workout interrupted: \(message)"
        }
    }

    nonisolated func workoutBuilder(
        _ workoutBuilder: HKLiveWorkoutBuilder,
        didCollectDataOf collectedTypes: Set<HKSampleType>
    ) {
        let type = HKQuantityType(.heartRate)
        guard collectedTypes.contains(type),
              let bpm = workoutBuilder.statistics(for: type)?
                  .mostRecentQuantity()?
                  .doubleValue(for: .count().unitDivided(by: .minute())) else { return }
        Task { @MainActor in self.heartRate = bpm }
    }

    nonisolated func workoutBuilderDidCollectEvent(_ workoutBuilder: HKLiveWorkoutBuilder) {}
}
