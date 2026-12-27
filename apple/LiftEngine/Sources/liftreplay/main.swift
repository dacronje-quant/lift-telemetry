// Replay a recording through the engine: liftreplay model.json samples.csv
// samples.csv: t,ax,ay,az,gx,gy,gz,rx,ry,rz at the model's rate (m/s^2, any gravity scale, rad/s)
import Foundation
import LiftEngine

let a = CommandLine.arguments
guard a.count == 3 else { print("usage: liftreplay model.json samples.csv"); exit(2) }
let model = try LiveModel(json: Data(contentsOf: URL(fileURLWithPath: a[1])))
let tracker = LiveTracker(model: model)
let rows = try String(contentsOfFile: a[2], encoding: .utf8).split(separator: "\n").map { $0.split(separator: ",").map { Double($0)! } }
let t0 = Date()
func f(_ x: Double) -> String { String(format: "%.3f", x) }
for r in rows {
    for e in tracker.push(MotionSample(t: r[0], acc: .init(r[1], r[2], r[3]), gravity: .init(r[4], r[5], r[6]), gyro: .init(r[7], r[8], r[9]))) {
        if case let .rep(t, x, n, _) = e { print("rep", f(t), x, n) }
    }
}
let sec = Date().timeIntervalSince(t0)
for s in tracker.finishWorkout() {
    print("set", s.exercise, s.bouts, f(s.start), f(s.end), f(s.meanVelocity ?? -1), f(s.velocityLoss ?? -1), s.reps.map { $0.map { f($0.meanVelocity) } ?? "-" }.joined(separator: " "), separator: "|")
}
FileHandle.standardError.write("\(rows.count) samples in \(f(sec)) s\n".data(using: .utf8)!)
