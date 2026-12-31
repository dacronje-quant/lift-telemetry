import Foundation

// MARK: - Sensor input

/// One device-motion sample using Core Motion units and sign conventions.
public struct MotionSample: Sendable, Equatable {
    /// Monotonic seconds, such as `CMDeviceMotion.timestamp`.
    public var timestamp: TimeInterval
    /// `CMDeviceMotion.userAcceleration`, in g.
    public var userAcceleration: SIMD3<Double>
    /// `CMDeviceMotion.gravity`, in g.
    public var gravity: SIMD3<Double>
    /// Radians per second.
    public var rotationRate: SIMD3<Double>
    /// Attitude quaternion stored as x, y, z, w.
    public var quaternion: SIMD4<Double>

    public init(
        timestamp: TimeInterval,
        userAcceleration: SIMD3<Double>,
        gravity: SIMD3<Double>,
        rotationRate: SIMD3<Double>,
        quaternion: SIMD4<Double> = SIMD4(0, 0, 0, 1)
    ) {
        self.timestamp = timestamp
        self.userAcceleration = userAcceleration
        self.gravity = gravity
        self.rotationRate = rotationRate
        self.quaternion = quaternion
    }
}

public struct HeartRateSample: Sendable, Equatable {
    public var date: Date
    public var bpm: Double

    public init(date: Date, bpm: Double) {
        self.date = date
        self.bpm = bpm
    }
}

/// One AirPods / headphone device-motion sample using Core Motion units and sign conventions.
public struct HeadphoneMotionSample: Sendable, Equatable {
    /// Monotonic seconds, such as `CMDeviceMotion.timestamp`.
    public var timestamp: TimeInterval
    /// `CMDeviceMotion.userAcceleration`, in g.
    public var userAcceleration: SIMD3<Double>
    /// `CMDeviceMotion.gravity`, in g.
    public var gravity: SIMD3<Double>
    /// Radians per second.
    public var rotationRate: SIMD3<Double>
    /// Attitude quaternion stored as x, y, z, w.
    public var quaternion: SIMD4<Double>
    /// `"left"`, `"right"`, or `"default"`.
    public var sensorLocation: String

    public init(
        timestamp: TimeInterval,
        userAcceleration: SIMD3<Double>,
        gravity: SIMD3<Double>,
        rotationRate: SIMD3<Double>,
        quaternion: SIMD4<Double> = SIMD4(0, 0, 0, 1),
        sensorLocation: String = "default"
    ) {
        self.timestamp = timestamp
        self.userAcceleration = userAcceleration
        self.gravity = gravity
        self.rotationRate = rotationRate
        self.quaternion = quaternion
        self.sensorLocation = sensorLocation
    }
}

// MARK: - profile_bundle.json

public struct ProfileBundle: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var generatedAt: String?
    public var exercises: [ExerciseProfile]
    public var muscleRecovery: [MuscleRecoverySnapshot]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case generatedAt = "generated_at"
        case exercises
        case muscleRecovery = "muscle_recovery"
    }

    public init(
        schemaVersion: Int = 1,
        generatedAt: String? = nil,
        exercises: [ExerciseProfile] = [],
        muscleRecovery: [MuscleRecoverySnapshot] = []
    ) {
        self.schemaVersion = schemaVersion
        self.generatedAt = generatedAt
        self.exercises = exercises
        self.muscleRecovery = muscleRecovery
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try values.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        generatedAt = try values.decodeIfPresent(String.self, forKey: .generatedAt)
        exercises = try values.decode([ExerciseProfile].self, forKey: .exercises)
        muscleRecovery = try values.decodeIfPresent(
            [MuscleRecoverySnapshot].self, forKey: .muscleRecovery
        ) ?? []
    }

    public static func load(from url: URL) throws -> ProfileBundle {
        try JSONDecoder().decode(ProfileBundle.self, from: Data(contentsOf: url))
    }

    public func exercise(id: String) -> ExerciseProfile? {
        exercises.first { $0.id == id }
    }
}

public enum ConcentricDirection: String, Codable, Sendable {
    case up
    case down
}

public struct ExerciseProfile: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var muscles: [String]
    /// Minimum velocity threshold: expected mean velocity at failure.
    public var minimumVelocity: Double
    public var romMeters: Double?
    public var concentricDirection: ConcentricDirection
    public var requiresEccentricFirst: Bool
    public var prototype: ExercisePrototype?

    enum CodingKeys: String, CodingKey {
        case id, name, muscles, prototype
        case minimumVelocity = "mvt_mps"
        case romMeters = "rom_m"
        case concentricDirection = "concentric_direction"
        case requiresEccentricFirst = "requires_eccentric_first"
    }

    public init(
        id: String,
        name: String,
        muscles: [String] = [],
        minimumVelocity: Double = 0.2,
        romMeters: Double? = nil,
        concentricDirection: ConcentricDirection = .up,
        requiresEccentricFirst: Bool = false,
        prototype: ExercisePrototype? = nil
    ) {
        self.id = id
        self.name = name
        self.muscles = muscles
        self.minimumVelocity = minimumVelocity
        self.romMeters = romMeters
        self.concentricDirection = concentricDirection
        self.requiresEccentricFirst = requiresEccentricFirst
        self.prototype = prototype
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(String.self, forKey: .id)
        name = try values.decodeIfPresent(String.self, forKey: .name) ?? id
        muscles = try values.decodeIfPresent([String].self, forKey: .muscles) ?? []
        minimumVelocity = try values.decodeIfPresent(Double.self, forKey: .minimumVelocity) ?? 0.2
        romMeters = try values.decodeIfPresent(Double.self, forKey: .romMeters)
        concentricDirection = try values.decodeIfPresent(
            ConcentricDirection.self, forKey: .concentricDirection
        ) ?? .up
        requiresEccentricFirst = try values.decodeIfPresent(
            Bool.self, forKey: .requiresEccentricFirst
        ) ?? false
        prototype = try values.decodeIfPresent(ExercisePrototype.self, forKey: .prototype)
    }
}

public struct ExercisePrototype: Codable, Sendable, Equatable {
    public var features: [String: FeatureStatistic]

    public init(features: [String: FeatureStatistic]) {
        self.features = features
    }
}

public struct FeatureStatistic: Codable, Sendable, Equatable {
    public var mean: Double
    public var std: Double

    public init(mean: Double, std: Double) {
        self.mean = mean
        self.std = std
    }
}

public struct MuscleRecoverySnapshot: Codable, Sendable, Equatable, Identifiable {
    public var muscle: String
    /// 0 (fatigued) through 100 (recovered).
    public var recoveryPercent: Double
    public var hoursToReady: Double?
    public var lastTrained: String?

    public var id: String { muscle }

    enum CodingKeys: String, CodingKey {
        case muscle
        case recoveryPercent = "recovery_pct"
        case hoursToReady = "hours_to_ready"
        case lastTrained = "last_trained"
    }

    public init(
        muscle: String,
        recoveryPercent: Double,
        hoursToReady: Double? = nil,
        lastTrained: String? = nil
    ) {
        self.muscle = muscle
        self.recoveryPercent = recoveryPercent
        self.hoursToReady = hoursToReady
        self.lastTrained = lastTrained
    }
}

// MARK: - Analysis

public struct RepSample: Codable, Sendable, Equatable, Identifiable {
    /// One-based position within the set.
    public var index: Int
    /// Concentric boundaries on the input sample clock.
    public var startTime: TimeInterval
    public var endTime: TimeInterval
    public var concentricDuration: TimeInterval
    public var eccentricDuration: TimeInterval?
    public var meanVelocity: Double
    public var peakVelocity: Double
    public var romMeters: Double

    public var id: Int { index }

    enum CodingKeys: String, CodingKey {
        case index
        case startTime = "start_s"
        case endTime = "end_s"
        case concentricDuration = "concentric_s"
        case eccentricDuration = "eccentric_s"
        case meanVelocity = "mean_velocity_mps"
        case peakVelocity = "peak_velocity_mps"
        case romMeters = "rom_m"
    }

    public init(
        index: Int,
        startTime: TimeInterval,
        endTime: TimeInterval,
        concentricDuration: TimeInterval,
        eccentricDuration: TimeInterval?,
        meanVelocity: Double,
        peakVelocity: Double,
        romMeters: Double
    ) {
        self.index = index
        self.startTime = startTime
        self.endTime = endTime
        self.concentricDuration = concentricDuration
        self.eccentricDuration = eccentricDuration
        self.meanVelocity = meanVelocity
        self.peakVelocity = peakVelocity
        self.romMeters = romMeters
    }
}

public struct FailureScore: Codable, Sendable, Equatable {
    /// Heuristic proximity to failure, 0 through 100.
    public var score: Double
    /// Nil until at least two reps provide a velocity trend.
    public var estimatedRIR: Double?
    public var effectiveReps: Double
    public var velocityLossPercent: Double

    enum CodingKeys: String, CodingKey {
        case score
        case estimatedRIR = "estimated_rir"
        case effectiveReps = "effective_reps"
        case velocityLossPercent = "velocity_loss_pct"
    }

    public init(
        score: Double,
        estimatedRIR: Double?,
        effectiveReps: Double,
        velocityLossPercent: Double
    ) {
        self.score = score
        self.estimatedRIR = estimatedRIR
        self.effectiveReps = effectiveReps
        self.velocityLossPercent = velocityLossPercent
    }
}

public struct FormAnalysis: Codable, Sendable, Equatable {
    public var baselineROM: Double?
    /// Signed recent change from baseline; negative means shorter reps.
    public var romDriftPercent: Double
    public var romVariationPercent: Double
    public var slipDetected: Bool
    public var firstSlipRep: Int?

    enum CodingKeys: String, CodingKey {
        case baselineROM = "baseline_rom_m"
        case romDriftPercent = "rom_drift_pct"
        case romVariationPercent = "rom_cv_pct"
        case slipDetected = "slip_detected"
        case firstSlipRep = "first_slip_rep"
    }

    public init(
        baselineROM: Double?,
        romDriftPercent: Double,
        romVariationPercent: Double,
        slipDetected: Bool,
        firstSlipRep: Int?
    ) {
        self.baselineROM = baselineROM
        self.romDriftPercent = romDriftPercent
        self.romVariationPercent = romVariationPercent
        self.slipDetected = slipDetected
        self.firstSlipRep = firstSlipRep
    }
}

public struct PrototypeMatch: Codable, Sendable, Equatable {
    public var exerciseID: String
    /// Root-mean-square standardized distance; lower is better.
    public var distance: Double
    /// Heuristic 0 through 1 value, not a calibrated probability.
    public var confidence: Double

    enum CodingKeys: String, CodingKey {
        case exerciseID = "exercise_id"
        case distance, confidence
    }

    public init(exerciseID: String, distance: Double, confidence: Double) {
        self.exerciseID = exerciseID
        self.distance = distance
        self.confidence = confidence
    }
}

public struct SetTelemetry: Codable, Sendable, Equatable {
    public var reps: [RepSample]
    public var failure: FailureScore
    public var form: FormAnalysis
    public var averageHeartRate: Double?
    public var peakHeartRate: Double?

    enum CodingKeys: String, CodingKey {
        case reps, failure, form
        case averageHeartRate = "avg_hr_bpm"
        case peakHeartRate = "peak_hr_bpm"
    }

    public init(
        reps: [RepSample],
        failure: FailureScore,
        form: FormAnalysis,
        averageHeartRate: Double? = nil,
        peakHeartRate: Double? = nil
    ) {
        self.reps = reps
        self.failure = failure
        self.form = form
        self.averageHeartRate = averageHeartRate
        self.peakHeartRate = peakHeartRate
    }
}

// MARK: - log.json

public struct SessionLog: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var sessionID: String
    public var startedAt: Date
    public var endedAt: Date
    public var sets: [LoggedSet]
    public var notes: String?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sessionID = "session_id"
        case startedAt = "started_at"
        case endedAt = "ended_at"
        case sets, notes
    }

    public init(
        schemaVersion: Int = 1,
        sessionID: String = UUID().uuidString,
        startedAt: Date,
        endedAt: Date,
        sets: [LoggedSet],
        notes: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.sessionID = sessionID
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.sets = sets
        self.notes = notes
    }
}

public struct LoggedSet: Codable, Sendable, Equatable {
    public var setIndex: Int
    public var exercise: String
    public var loadKg: Double
    public var reps: Int
    /// User-reported reps in reserve, separate from the sensor estimate.
    public var rir: Double?
    /// Seconds relative to the recording start.
    public var startSeconds: Double
    public var endSeconds: Double
    public var telemetry: SetTelemetry?

    enum CodingKeys: String, CodingKey {
        case setIndex = "set_index"
        case exercise
        case loadKg = "load_kg"
        case reps, rir
        case startSeconds = "start_s"
        case endSeconds = "end_s"
        case telemetry
    }

    public init(
        setIndex: Int,
        exercise: String,
        loadKg: Double,
        reps: Int,
        rir: Double? = nil,
        startSeconds: Double,
        endSeconds: Double,
        telemetry: SetTelemetry? = nil
    ) {
        self.setIndex = setIndex
        self.exercise = exercise
        self.loadKg = loadKg
        self.reps = reps
        self.rir = rir
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.telemetry = telemetry
    }
}
