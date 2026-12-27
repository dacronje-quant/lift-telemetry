import XCTest
@testable import LiftEngine

/// The watch must say exactly what vbt.live says. Fixture: apple/make_fixture.py.
final class ParityTests: XCTestCase {
    struct Rep: Decodable { let t: Double, exercise: String, n: Int }
    struct Expected: Decodable { let exercise: String, bouts: [Int], start: Double, end: Double, rest: Double?, loss: Double?, speeds: [Double?], rom: [Double?] }
    struct Workout: Decodable { let samples: [[Double]], reps: [Rep], sets: [Expected] }

    func load(_ name: String) throws -> Data {
        try Data(contentsOf: Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures")!)
    }
    func sample(_ r: [Double]) -> MotionSample {
        MotionSample(t: r[0], acc: .init(r[1], r[2], r[3]), gravity: .init(r[4], r[5], r[6]), gyro: .init(r[7], r[8], r[9]))
    }

    func testSameRepsAndSetsAsPython() throws {
        let w = try JSONDecoder().decode(Workout.self, from: load("workout"))
        let tracker = LiveTracker(model: try LiveModel(json: load("model")))
        var reps: [(Double, String, Int)] = []
        for r in w.samples {
            for case let .rep(t, x, n, _) in tracker.push(sample(r)) { reps.append((t, x, n)) }
        }
        XCTAssertEqual(reps.count, w.reps.count)
        for (a, b) in zip(reps, w.reps) {
            XCTAssertEqual(a.0, b.t, accuracy: 0.011); XCTAssertEqual(a.1, b.exercise); XCTAssertEqual(a.2, b.n)
        }
        let sets = tracker.finishWorkout()
        XCTAssertEqual(sets.map(\.exercise), w.sets.map(\.exercise))
        XCTAssertEqual(sets.map(\.bouts), w.sets.map(\.bouts))
        for (a, b) in zip(sets, w.sets) {
            XCTAssertEqual(a.start, b.start, accuracy: 0.011); XCTAssertEqual(a.end, b.end, accuracy: 0.011)
            XCTAssertEqual(a.restBefore ?? -1, b.rest ?? -1, accuracy: 0.11)
            XCTAssertEqual(a.velocityLoss ?? -1, b.loss ?? -1, accuracy: 0.3)
            for (x, y) in zip(a.reps, zip(b.speeds, b.rom)) {
                XCTAssertEqual(x?.meanVelocity ?? -1, y.0 ?? -1, accuracy: 0.002)
                XCTAssertEqual(x?.rangeOfMotion ?? -1, y.1 ?? -1, accuracy: 0.002)
            }
        }
    }

    func testPlanNamesTheLift() throws {
        let w = try JSONDecoder().decode(Workout.self, from: load("workout"))
        let tracker = LiveTracker(model: try LiveModel(json: load("model")), plan: [("Curl (EZ Bar)", "curl")])
        for r in w.samples { _ = tracker.push(sample(r)) }
        XCTAssertEqual(Set(tracker.finishWorkout().map(\.exercise)), ["Curl (EZ Bar)"])
    }
}
