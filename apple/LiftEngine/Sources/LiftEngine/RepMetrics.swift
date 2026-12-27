import Foundation

/// The lifting phase of one rep. Speeds in m/s, vertical.
public struct RepMetrics: Sendable, Equatable {
    public var start: Double, end: Double
    public var meanVelocity: Double, peakVelocity: Double
    public var rangeOfMotion: Double          // m
    public var liftSeconds: Double
    /// Vertical velocity through the lifting phase, resampled to 24 points: its shape.
    public var curve: [Double]
    /// False when the numbers can't be trusted (the rep still counts).
    public var plausible = true
}

/// Speed, range and shape of consecutive reps (vbt.live.rep_metrics). Each stretch between two
/// `edges` holds exactly one lifting phase; the bar stands still where it turns, so speed is
/// integrated from one turning point to the next.
func repMetrics(t: [Double], up: [Double], edges: [Double], exercise x: LiveModel.Exercise,
                model m: LiveModel) -> [RepMetrics?] {
    let n = edges.count - 1, fs = m.fs
    guard n >= 1 else { return [] }
    guard up.count >= 40, x.has_speed else { return Array(repeating: nil, count: n) }
    let acc = filtfilt(m.filters.lp6, up), sign = x.concentric_up ? 1.0 : -1.0
    let c = driftFreeVelocity(acc, fs: fs).map { sign * $0 }
    let ix = edges.map { min(lowerBound(t, $0), t.count - 1) }
    return (0..<n).map { i in
        let k = (ix[i]..<max(ix[i + 1], ix[i] + 1)).reduce(ix[i]) { c[$1] > c[$0] ? $1 : $0 }
        var a = k, b = k
        while a > 0, c[a - 1] > 0 { a -= 1 }
        while b < c.count - 1, c[b + 1] > 0 { b += 1 }
        if Double(b - a) < 0.25 * fs { return nil }
        // at rest at both ends: integrate, then take out the straight-line drift
        var v = integrate(Array(acc[a...b]), dt: 1 / fs)
        let drift = v[v.count - 1], last = Double(v.count - 1)
        for j in v.indices { v[j] -= drift * Double(j) / last }
        let s = v.map { sign * $0 }
        let top = s.indices.reduce(0) { s[$1] > s[$0] ? $1 : $0 }
        let thr = 0.05 * max(s[top], 1e-6)
        var l = top, h = top
        while l > 0, s[l - 1] > thr { l -= 1 }
        while h < s.count - 1, s[h + 1] > thr { h += 1 }
        let on = s[l...h].map(abs)
        let travel = zip(on.dropFirst(), on).reduce(0) { $0 + ($1.0 + $1.1) / 2 } / fs
        let curve = (0..<24).map { q -> Double in
            let u = last * Double(q) / 23, j = min(Int(u), v.count - 2)
            return v[j] + (v[j + 1] - v[j]) * (u - Double(j))
        }
        return RepMetrics(start: t[a], end: t[b], meanVelocity: on.reduce(0, +) / Double(on.count),
                          peakVelocity: on.max()!, rangeOfMotion: travel, liftSeconds: Double(on.count) / fs, curve: curve)
    }
}

/// The last rep has no next one to end it, so holding the bar before the re-rack would count as
/// part of it. Cap it at 1.5 x the set's usual rep.
func trimLast(_ e: [Double]) -> [Double] {
    guard e.count >= 4 else { return e }
    let head = Array(e.dropLast()), usual = median(zip(head.dropFirst(), head).map { $0 - $1 })
    return head + [min(e[e.count - 1], head[head.count - 1] + 1.5 * usual)]
}

/// First index with a[i] >= x.
func lowerBound(_ a: [Double], _ x: Double) -> Int {
    var lo = 0, hi = a.count
    while lo < hi { let m = (lo + hi) / 2; if a[m] < x { lo = m + 1 } else { hi = m } }
    return lo
}

/// Mark reps whose numbers can't be trusted, against the rest of the set. Never for being slow:
/// a grinding last rep is the one that says how hard the set was.
func flagImplausible(_ reps: inout [RepMetrics?]) {
    let r = reps.compactMap { $0 }
    guard r.count >= 3 else { return }
    let rom = median(r.map(\.rangeOfMotion)), v = median(r.map(\.meanVelocity))
    for i in reps.indices {
        guard let q = reps[i] else { continue }
        reps[i]!.plausible = 0.5 * rom <= q.rangeOfMotion && q.rangeOfMotion <= 1.8 * rom && q.meanVelocity <= 2.5 * v
    }
}
