import Foundation

/// One raw motion sample. On the watch: CMDeviceMotion userAcceleration and gravity (in g)
/// times 9.80665, rotationRate as it is.
public struct MotionSample: Sendable {
    public var t: Double
    public var acc: SIMD3<Double>      // m/s^2, gravity removed
    public var gravity: SIMD3<Double>  // points down, any scale
    public var gyro: SIMD3<Double>     // rad/s
    public init(t: Double, acc: SIMD3<Double>, gravity: SIMD3<Double>, gyro: SIMD3<Double>) {
        self.t = t; self.acc = acc; self.gravity = gravity; self.gyro = gyro
    }
}

@inline(__always) func dot(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double { a.x * b.x + a.y * b.y + a.z * b.z }
@inline(__always) func norm(_ a: SIMD3<Double>) -> Double { dot(a, a).squareRoot() }

/// Turns samples into the model's 10 features. No look-ahead (vbt.live.FrontEnd).
struct FrontEnd {
    private let b: [Double], a: [Double], k: Double, fs: Double
    private var z0 = [Double](repeating: 0, count: 8), z1 = [Double](repeating: 0, count: 8)
    private var g0: SIMD3<Double>?
    private var v = 0.0, vSlow = 0.0, p = 0.0

    init(_ m: LiveModel) {
        b = m.filters.front_lp3.b; a = m.filters.front_lp3.a
        fs = m.fs; k = exp(-1 / (m.fs * m.tau_s))
    }

    mutating func callAsFunction(_ s: MotionSample) -> [Double] {
        let g = s.gravity / (norm(s.gravity) + 1e-12)
        if g0 == nil { g0 = g }
        let r = g0!
        let up = dot(s.acc, g)              // Apple's user acceleration points against the movement
        let d = g - r
        var f = [up, s.gyro.x, s.gyro.y, s.gyro.z, d.x, d.y, d.z, norm(s.acc - up * g)]
        for i in 0..<8 {
            let x = f[i], y = b[0] * x + z0[i]
            z0[i] = b[1] * x - a[1] * y + z1[i]
            z1[i] = b[2] * x - a[2] * y
            f[i] = y
        }
        v = k * v + f[0] / fs
        vSlow = k * vSlow + (1 - k) * v
        let w = v - vSlow
        p = k * p + w / fs
        let turn = (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]).squareRoot()
        return [f[4] + r.x, f[5] + r.y, f[6] + r.z, f[1] / 2, f[2] / 2, f[3] / 2, w / 0.3, p / 0.2,
                0.5 * log(max(f[7], -0.25) + 0.3), 0.5 * log(turn + 0.1)]
    }
}

/// Zero-phase filtering of a short stretch that is already over (scipy.signal.filtfilt).
func filtfilt(_ f: LiveModel.Filter, _ x: [Double]) -> [Double] {
    let n = f.b.count, pad = min(3 * n, x.count - 1)
    guard pad > 0 else { return x }
    var e = (1...pad).reversed().map { 2 * x[0] - x[$0] } + x
    let last = x[x.count - 1]
    e += (1...pad).map { 2 * last - x[x.count - 1 - $0] }
    func pass(_ u: [Double]) -> [Double] {
        var z = f.zi.map { $0 * u[0] }, out = u
        for i in u.indices {
            let y = f.b[0] * u[i] + z[0]
            for j in 0..<(n - 2) { z[j] = f.b[j + 1] * u[i] + z[j + 1] - f.a[j + 1] * y }
            z[n - 2] = f.b[n - 1] * u[i] - f.a[n - 1] * y
            out[i] = y
        }
        return out
    }
    let y = Array(pass(Array(pass(e).reversed())).reversed())
    return Array(y[pad..<(y.count - pad)])
}

func integrate(_ x: [Double], dt: Double) -> [Double] {
    var out = [Double](repeating: 0, count: x.count)
    for i in 1..<max(1, x.count) { out[i] = out[i - 1] + (x[i] + x[i - 1]) / 2 * dt }
    return out
}

/// Vertical velocity without drift: within a set the hand is still or moves up as much as down, so the
/// running median of the integrated acceleration is the drift (vbt.workout.drift_free_velocity).
func driftFreeVelocity(_ smoothed: [Double], fs: Double) -> [Double] {
    var v = integrate(smoothed, dt: 1 / fs)
    let step = max(1, Int((fs / 12.5).rounded())), f = fs / Double(step)
    func odd(_ s: Double) -> Int { 2 * Int(s * f / 2) + 1 }
    let x = stride(from: 0, to: v.count, by: step).map { v[$0] }
    func windowed(_ x: [Double], _ n: Int, _ g: ([Double]) -> Double) -> [Double] {
        x.indices.map { i in g((i - n / 2...i + n / 2).map { x[min(max($0, 0), x.count - 1)] }) }
    }
    let base = windowed(windowed(x, odd(6.4), median), odd(4)) { $0.reduce(0, +) / Double($0.count) }
    for i in v.indices {
        let u = Double(i) / Double(step), j = min(Int(u), base.count - 1), k = min(j + 1, base.count - 1)
        v[i] -= base[j] + (base[k] - base[j]) * (u - Double(j))
    }
    return v
}

func median(_ x: [Double]) -> Double {
    let s = x.sorted(), n = s.count
    return n == 0 ? .nan : n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}
