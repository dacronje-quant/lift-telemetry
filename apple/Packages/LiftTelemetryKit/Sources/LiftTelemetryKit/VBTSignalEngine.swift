import Foundation

/// Second-order Butterworth section in transposed direct form II.
public struct ButterworthBiquad: Sendable {
    private let b0, b1, b2, a1, a2: Double
    private var s1 = 0.0
    private var s2 = 0.0

    private enum Kind { case lowPass, highPass }

    private init(kind: Kind, cutoff: Double, sampleRate: Double) {
        precondition(cutoff > 0 && cutoff < sampleRate / 2, "Cutoff must be below Nyquist")
        let omega = 2 * Double.pi * cutoff / sampleRate
        let cosine = cos(omega)
        let alpha = sin(omega) / 2.0.squareRoot()
        let scale = 1 / (1 + alpha)
        switch kind {
        case .lowPass:
            b0 = (1 - cosine) * 0.5 * scale
            b1 = (1 - cosine) * scale
        case .highPass:
            b0 = (1 + cosine) * 0.5 * scale
            b1 = -(1 + cosine) * scale
        }
        b2 = b0
        a1 = -2 * cosine * scale
        a2 = (1 - alpha) * scale
    }

    public static func lowPass(cutoff: Double, sampleRate: Double) -> Self {
        Self(kind: .lowPass, cutoff: cutoff, sampleRate: sampleRate)
    }

    public static func highPass(cutoff: Double, sampleRate: Double) -> Self {
        Self(kind: .highPass, cutoff: cutoff, sampleRate: sampleRate)
    }

    public mutating func process(_ input: Double) -> Double {
        let output = b0 * input + s1
        s1 = b1 * input - a1 * output + s2
        s2 = b2 * input - a2 * output
        return output
    }

    /// Sets internal state as if `input` had been constant indefinitely.
    public mutating func settle(at input: Double) {
        let output = input * (b0 + b1 + b2) / (1 + a1 + a2)
        s2 = b2 * input - a2 * output
        s1 = b1 * input - a1 * output + s2
    }
}

/// Streaming rep detector. Confine each instance to one queue or actor.
public struct VBTSignalEngine: Sendable {
    public struct Configuration: Sendable {
        public var sampleRate = 100.0
        public var highPassCutoff = 0.1
        public var lowPassCutoff = 6.0
        /// Velocity needed to confirm a new movement direction, in m/s.
        public var velocityHysteresis = 0.05
        public var minimumROM = 0.12
        public var phaseDuration: ClosedRange<Double> = 0.2...8.0
        /// Stationary limits in m/s² and rad/s.
        public var quietAcceleration = 0.25
        public var quietRotation = 0.35
        public var maximumGap = 0.1
        /// Fractional ROM loss considered a form slip on consecutive reps.
        public var romSlipFraction = 0.15

        public init() {}
    }

    private struct Point: Sendable {
        var time: Double
        var acceleration: Double
    }

    private struct Phase {
        var sign: Double
        var start: Double
        var end: Double
    }

    private struct Measurement {
        var start: Double
        var end: Double
        var rom: Double
        var peakVelocity: Double
        var duration: Double { end - start }
    }

    private static let standardGravity = 9.80665
    private static let historySeconds = 12.0

    public let configuration: Configuration
    public private(set) var exercise: ExerciseProfile?
    public private(set) var reps: [RepSample] = []
    /// Provisional vertical wrist velocity, positive upwards.
    public private(set) var velocity = 0.0

    private var lowPass: ButterworthBiquad
    private var highPass: ButterworthBiquad
    private var history: [Point] = []
    private var lastTime: Double?
    private var previousAcceleration = 0.0
    private var quietSince: Double?
    private var phaseSign = 0.0
    private var phaseStart = 0.0
    private var pendingEnd: Double?
    private var lastZeroTime: Double?
    private var lastEccentric: Measurement?

    private var activeSamples = 0
    private var gravitySum = SIMD3<Double>.zero
    private var gyroSquaredSum = 0.0
    private var accelerationSquaredSum = 0.0

    public init(configuration: Configuration = .init(), exercise: ExerciseProfile? = nil) {
        self.configuration = configuration
        self.exercise = exercise
        lowPass = .lowPass(cutoff: configuration.lowPassCutoff, sampleRate: configuration.sampleRate)
        highPass = .highPass(cutoff: configuration.highPassCutoff, sampleRate: configuration.sampleRate)
    }

    /// Clears the previous set and selects the next exercise.
    public mutating func reset(exercise: ExerciseProfile?) {
        self = Self(configuration: configuration, exercise: exercise)
    }

    /// Returns a rep when its concentric phase has been confirmed complete.
    public mutating func process(_ sample: MotionSample) -> RepSample? {
        let gravityLength = Self.dot(sample.gravity, sample.gravity).squareRoot()
        let checksum = sample.timestamp + sample.userAcceleration.sum()
            + sample.gravity.sum() + sample.rotationRate.sum()
        guard checksum.isFinite, gravityLength > 0.5 else { return nil }

        // Core Motion reports gravity + userAcceleration = 0 in free fall, so its
        // user acceleration has the opposite sign to kinematic acceleration.
        // Projecting onto downward gravity therefore yields acceleration upwards.
        let unitGravity = sample.gravity / gravityLength
        let vertical = Self.dot(sample.userAcceleration, unitGravity) * Self.standardGravity
        let time = sample.timestamp

        guard let previousTime = lastTime else {
            restart(at: time, acceleration: vertical)
            return nil
        }
        let dt = time - previousTime
        guard dt > 0 else { return nil }
        guard dt <= configuration.maximumGap else {
            restart(at: time, acceleration: vertical)
            return nil
        }
        lastTime = time

        let smoothed = lowPass.process(vertical)
        let bandPassed = highPass.process(smoothed)
        history.append(Point(time: time, acceleration: smoothed))
        trimHistory(now: time)

        let previousVelocity = velocity
        velocity += 0.5 * (previousAcceleration + bandPassed) * dt
        previousAcceleration = bandPassed

        let gyroSquared = Self.dot(sample.rotationRate, sample.rotationRate)
        let stationary = updateStationary(
            time: time, acceleration: bandPassed, gyro: gyroSquared.squareRoot()
        )
        if stationary {
            velocity = 0
            previousAcceleration = 0
            highPass.settle(at: smoothed)
        } else if velocity * previousVelocity <= 0 {
            let change = abs(velocity) + abs(previousVelocity)
            lastZeroTime = change > 0
                ? previousTime + dt * abs(previousVelocity) / change
                : time
        }

        if phaseSign != 0 {
            activeSamples += 1
            gravitySum += unitGravity
            gyroSquaredSum += gyroSquared
            accelerationSquaredSum += bandPassed * bandPassed
        }

        guard let phase = advancePhase(time: time, stationary: stationary) else { return nil }
        return complete(phase)
    }

    /// Finalizes a pending turnaround and returns the analysis. Call `reset` before the next set.
    public mutating func finishSet(heartRates: [Double] = []) -> SetTelemetry {
        if phaseSign != 0, let end = pendingEnd {
            _ = complete(Phase(sign: phaseSign, start: phaseStart, end: end))
        }
        phaseSign = 0
        pendingEnd = nil
        let valid = heartRates.filter { $0.isFinite && $0 > 0 }
        return SetTelemetry(
            reps: reps,
            failure: failureScore,
            form: formAnalysis,
            averageHeartRate: valid.isEmpty ? nil : valid.reduce(0, +) / Double(valid.count),
            peakHeartRate: valid.max()
        )
    }

    // MARK: - Set analysis

    public var failureScore: FailureScore {
        guard let last = reps.last, reps.count >= 2 else {
            return FailureScore(score: 0, estimatedRIR: nil, effectiveReps: 0, velocityLossPercent: 0)
        }
        let velocities = reps.map(\.meanVelocity)
        let bestIndex = velocities.indices.max { velocities[$0] < velocities[$1] } ?? 0
        let best = velocities[bestIndex]
        let recent = 0.7 * last.meanVelocity + 0.3 * velocities[velocities.count - 2]
        let threshold = exercise?.minimumVelocity ?? 0.2
        let loss = Self.unit((best - last.meanVelocity) / max(best, 0.01))

        let proximity: Double
        if recent <= threshold {
            proximity = 1
        } else {
            proximity = Self.unit((best - recent) / max(best - threshold, 0.05))
        }
        let fastest = reps.map(\.concentricDuration).min() ?? last.concentricDuration
        let slowdown = Self.unit(last.concentricDuration / max(fastest, 0.01) - 1)
        let score = 100 * Self.unit(
            0.6 * proximity + 0.25 * Self.unit(loss / 0.4) + 0.15 * slowdown
        )

        let scoreRIR = 10 * pow(1 - score / 100, 1.5)
        var rir = scoreRIR
        let trend = Array(velocities[bestIndex...])
        if trend.count >= 3 {
            let slope = Self.slope(trend)
            if slope < -0.003 {
                let projected = min(max((recent - threshold) / -slope, 0), 10)
                rir = 0.6 * projected + 0.4 * scoreRIR
            }
        }
        if recent <= threshold { rir = 0 }
        rir = min(max(rir, 0), 10)
        // Reps completed with approximately four or fewer in reserve.
        let effective = min(Double(reps.count), max(0, 5 - rir))
        return FailureScore(
            score: score,
            estimatedRIR: rir,
            effectiveReps: effective,
            velocityLossPercent: 100 * loss
        )
    }

    public var formAnalysis: FormAnalysis {
        let roms = reps.map(\.romMeters)
        guard roms.count >= 3 else {
            return FormAnalysis(
                baselineROM: roms.isEmpty ? nil : Self.median(roms),
                romDriftPercent: 0,
                romVariationPercent: 0,
                slipDetected: false,
                firstSlipRep: nil
            )
        }
        let baseline = max(Self.median(Array(roms.prefix(3))), 0.01)
        let recent = Self.median(Array(roms.suffix(2)))
        let mean = roms.reduce(0, +) / Double(roms.count)
        let variance = roms.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(roms.count - 1)
        let limit = baseline * (1 - configuration.romSlipFraction)
        let slipIndex = roms.indices.dropFirst(3).first {
            roms[$0] < limit && $0 + 1 < roms.count && roms[$0 + 1] < limit
        }
        return FormAnalysis(
            baselineROM: baseline,
            romDriftPercent: 100 * (recent / baseline - 1),
            romVariationPercent: 100 * variance.squareRoot() / max(mean, 0.01),
            slipDetected: slipIndex != nil,
            firstSlipRep: slipIndex.map { reps[$0].index }
        )
    }

    /// Features using the same names as `ExercisePrototype.features`.
    public var prototypeFeatures: [String: Double] {
        guard activeSamples > 0, !reps.isEmpty else { return [:] }
        let count = Double(activeSamples)
        let gravity = gravitySum / count
        let repCount = Double(reps.count)
        return [
            "gravity_x": gravity.x,
            "gravity_y": gravity.y,
            "gravity_z": gravity.z,
            "gyro_rms": (gyroSquaredSum / count).squareRoot(),
            "accel_rms": (accelerationSquaredSum / count).squareRoot(),
            "rom_m": reps.reduce(0) { $0 + $1.romMeters } / repCount,
            "concentric_s": reps.reduce(0) { $0 + $1.concentricDuration } / repCount
        ]
    }

    /// Returns candidates ordered from closest to farthest.
    public func matchPrototypes(in bundle: ProfileBundle) -> [PrototypeMatch] {
        let observed = prototypeFeatures
        let candidates: [(id: String, distance: Double)] = bundle.exercises.compactMap { profile in
            guard let prototype = profile.prototype else { return nil }
            let squares: [Double] = prototype.features.compactMap { name, statistic in
                guard let value = observed[name] else { return nil }
                let standardized = (value - statistic.mean) / max(abs(statistic.std), 0.02)
                return standardized * standardized
            }
            guard squares.count >= 3 else { return nil }
            return (profile.id, (squares.reduce(0, +) / Double(squares.count)).squareRoot())
        }
        let likelihoods = candidates.map { exp(-0.5 * $0.distance * $0.distance) }
        let total = likelihoods.reduce(0, +)
        return zip(candidates, likelihoods).map { candidate, likelihood in
            // Combine relative ranking with absolute fit so poor matches stay uncertain.
            let confidence = total > 0 ? (likelihood / total) * likelihood.squareRoot() : 0
            return PrototypeMatch(
                exerciseID: candidate.id, distance: candidate.distance, confidence: confidence
            )
        }.sorted { $0.distance < $1.distance }
    }

    // MARK: - Segmentation

    private mutating func restart(at time: Double, acceleration: Double) {
        lowPass.settle(at: acceleration)
        highPass.settle(at: acceleration)
        history = [Point(time: time, acceleration: acceleration)]
        lastTime = time
        velocity = 0
        previousAcceleration = 0
        quietSince = nil
        phaseSign = 0
        pendingEnd = nil
        lastZeroTime = time
        lastEccentric = nil
    }

    private mutating func updateStationary(time: Double, acceleration: Double, gyro: Double) -> Bool {
        guard abs(acceleration) < configuration.quietAcceleration,
              gyro < configuration.quietRotation else {
            quietSince = nil
            return false
        }
        let since = quietSince ?? time
        quietSince = since
        let duration = time - since
        // A slow grind can have little acceleration, so moving wrists need longer confirmation.
        return duration >= 0.8 || (duration >= 0.25 && abs(velocity) < 0.12)
    }

    private mutating func advancePhase(time: Double, stationary: Bool) -> Phase? {
        let threshold = configuration.velocityHysteresis
        if phaseSign == 0 {
            if stationary {
                lastZeroTime = time
            } else if abs(velocity) > threshold {
                phaseSign = velocity > 0 ? 1 : -1
                phaseStart = lastZeroTime ?? time
                pendingEnd = nil
            }
            return nil
        }

        if stationary {
            let end = pendingEnd ?? max(phaseStart, quietSince ?? time)
            let phase = Phase(sign: phaseSign, start: phaseStart, end: end)
            phaseSign = 0
            pendingEnd = nil
            lastZeroTime = time
            return phase
        }

        let along = velocity * phaseSign
        if along <= 0, pendingEnd == nil {
            pendingEnd = lastZeroTime ?? time
        } else if along > threshold {
            pendingEnd = nil
        }
        guard along < -threshold, let end = pendingEnd else { return nil }

        let phase = Phase(sign: phaseSign, start: phaseStart, end: end)
        phaseSign = -phaseSign
        phaseStart = lastZeroTime ?? end
        pendingEnd = nil
        return phase
    }

    private mutating func complete(_ phase: Phase) -> RepSample? {
        guard configuration.phaseDuration.contains(phase.end - phase.start),
              let measurement = measure(phase) else { return nil }
        let expectedMinimum = (exercise?.romMeters ?? 0) * 0.35
        guard measurement.rom >= max(configuration.minimumROM, expectedMinimum) else { return nil }

        let concentricSign = exercise?.concentricDirection == .down ? -1.0 : 1.0
        guard phase.sign == concentricSign else {
            lastEccentric = measurement
            return nil
        }
        let eccentric = lastEccentric.flatMap {
            measurement.start - $0.end <= 4 ? $0 : nil
        }
        lastEccentric = nil
        if exercise?.requiresEccentricFirst == true, eccentric == nil { return nil }

        let rep = RepSample(
            index: reps.count + 1,
            startTime: measurement.start,
            endTime: measurement.end,
            concentricDuration: measurement.duration,
            eccentricDuration: eccentric?.duration,
            meanVelocity: measurement.rom / measurement.duration,
            peakVelocity: measurement.peakVelocity,
            romMeters: measurement.rom
        )
        reps.append(rep)
        return rep
    }

    /// Reintegrates low-passed acceleration with zero velocity at both turnarounds.
    /// A small time search compensates for high-pass phase lead: for a sinusoidal
    /// phase, displacement is greatest when its boundaries are correctly aligned.
    private func measure(_ phase: Phase) -> Measurement? {
        stride(from: -0.1, through: 0.26, by: 0.02)
            .compactMap {
                integrate(start: phase.start + $0, end: phase.end + $0, sign: phase.sign)
            }
            .max { $0.rom < $1.rom }
    }

    private func integrate(start: Double, end: Double, sign: Double) -> Measurement? {
        guard let first = history.first, let last = history.last,
              first.time <= start, last.time >= end else { return nil }
        let lower = historyIndex(at: start)
        var upper = historyIndex(at: end)
        if upper == history.count { upper -= 1 }
        guard upper - lower >= 3 else { return nil }

        let points = history[lower...upper]
        var velocities = [0.0]
        velocities.reserveCapacity(points.count)
        for (left, right) in zip(points, points.dropFirst()) {
            let step = 0.5 * (left.acceleration + right.acceleration) * (right.time - left.time)
            velocities.append(velocities[velocities.count - 1] + step * sign)
        }

        let origin = history[lower].time
        let duration = history[upper].time - origin
        let drift = velocities[velocities.count - 1] / duration
        var displacement = 0.0
        var peak = 0.0
        var previous = 0.0
        for offset in 1..<velocities.count {
            let point = history[lower + offset]
            let corrected = velocities[offset] - drift * (point.time - origin)
            let dt = point.time - history[lower + offset - 1].time
            displacement += 0.5 * (previous + corrected) * dt
            peak = max(peak, corrected)
            previous = corrected
        }
        return Measurement(
            start: origin, end: origin + duration, rom: displacement, peakVelocity: peak
        )
    }

    private func historyIndex(at time: Double) -> Int {
        var low = 0
        var high = history.count
        while low < high {
            let middle = (low + high) / 2
            if history[middle].time < time { low = middle + 1 } else { high = middle }
        }
        return low
    }

    private mutating func trimHistory(now: Double) {
        guard let first = history.first, now - first.time > 2 * Self.historySeconds else { return }
        history.removeFirst(historyIndex(at: now - Self.historySeconds))
    }

    // MARK: - Math

    private static func dot(_ left: SIMD3<Double>, _ right: SIMD3<Double>) -> Double {
        (left * right).sum()
    }

    private static func unit(_ value: Double) -> Double {
        min(max(value, 0), 1)
    }

    private static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2)
            ? 0.5 * (sorted[middle - 1] + sorted[middle])
            : sorted[middle]
    }

    private static func slope(_ values: [Double]) -> Double {
        let center = Double(values.count - 1) / 2
        let mean = values.reduce(0, +) / Double(values.count)
        var numerator = 0.0
        var denominator = 0.0
        for (index, value) in values.enumerated() {
            let x = Double(index) - center
            numerator += x * (value - mean)
            denominator += x * x
        }
        return denominator > 0 ? numerator / denominator : 0
    }
}
