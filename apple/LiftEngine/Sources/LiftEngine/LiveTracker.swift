import Foundation

/// A finished set.
public struct LiftSet: Sendable {
    public var exercise: String, key: String
    /// Reps per side for split squats and lunges, one number otherwise.
    public var bouts: [Int]
    public var start: Double, end: Double
    public var restBefore: Double?
    /// Seconds per rep, for every lift.
    public var tempo: [Double]
    public var reps: [RepMetrics?]
    public var repCount: Int { bouts.reduce(0, +) }

    var good: [RepMetrics] { reps.compactMap { $0 }.filter(\.plausible) }
    public var meanVelocity: Double? { good.isEmpty ? nil : good.map(\.meanVelocity).reduce(0, +) / Double(good.count) }
    public var bestVelocity: Double? { good.map(\.meanVelocity).max() }
    /// % drop from the fastest rep to the mean of the last two.
    public var velocityLoss: Double? {
        let v = good.map(\.meanVelocity)
        guard v.count >= 3, let best = v.max(), best > 0 else { return nil }
        return 100 * (best - (v[v.count - 1] + v[v.count - 2]) / 2) / best
    }
}

public enum LiveEvent: Sendable {
    /// Right after each rep.
    case rep(t: Double, exercise: String, n: Int, ended: Double)
    /// About a second later, once the weight is still.
    case speed(t: Double, exercise: String, n: Int, rep: RepMetrics)
    case set(LiftSet)
    /// The other leg joined the last set.
    case setUpdate(LiftSet)
}

public enum LivePhase: Equatable, Sendable {
    case rest(since: Double?)
    case setup(exercise: String)
    case lifting(exercise: String, reps: Int)
}

/// Names the exercise and counts reps while the set is going on. Same algorithm, constants and
/// results as `vbt.live.LiveTracker`; see that file for the reasoning.
public final class LiveTracker {
    /// Where a path has been: finished sets, start times of the reps in this one.
    private final class Starts { let t: Double, prev: Starts?; init(_ t: Double, _ p: Starts?) { self.t = t; prev = p } }
    private final class Done {
        let prev: Done?, e: Int, starts: Starts, n: Int, end: Double
        init(_ p: Done?, _ e: Int, _ s: Starts, _ n: Int, _ end: Double) { prev = p; self.e = e; starts = s; self.n = n; self.end = end }
    }
    private struct Token { var done: Done?; var starts: Starts?; var n = 0; var end: Double? }

    public private(set) var sets: [LiftSet] = []
    public private(set) var phase: LivePhase = .rest(since: nil)

    private let m: LiveModel, ex: [LiveModel.Exercise], plan: [(name: String, key: String)]?
    private let nE: Int, Q: Int, F: Int, L: Int
    private let mu: [Double], iv: [Double], logdet: [Double], ls: [Double], ln: [Double]
    private let bgMu: [Double], bgIv: [Double], bgC: [Double]
    private var front: FrontEnd, count = 0
    private var D: [Double], bg = 0.0, tok: [Token?], done: Done?
    private var t: [Double] = [], up: [Double] = []
    private let keep: Int
    private var doneUntil = -Double.infinity, shown = 0
    private var due: [(at: Double, starts: Starts, end: Double, e: Int, n: Int)] = []
    private static let never = -1e18

    /// - Parameter plan: today's exercises with their kind of lift (`LiveModel.Exercise.key`), if known.
    ///   Limits the search to those kinds and settles names the wrist can't tell apart. Lifts that leave
    ///   the watch hand still are only looked for when planned.
    public init(model: LiveModel, plan: [(name: String, key: String)]? = nil, keepSeconds: Double = 300) {
        m = model; self.plan = plan
        ex = model.exercises.filter { e in plan.map { $0.contains { $0.key == e.key } } ?? e.wrist_visible }
        let (k, j) = (model.phases, model.edge_states)
        nE = ex.count; Q = k + 2 * j; F = j; L = j + k - 1
        mu = ex.flatMap { $0.mu.flatMap { $0 } }
        iv = ex.flatMap { $0.var.flatMap { $0.map { 1 / $0 } } }
        logdet = ex.flatMap { $0.var.map { $0.reduce(0) { $0 + log($1) } } }
        ls = ex.flatMap { $0.dur.map { model.trans * log(1 - 1 / $0) } }
        ln = ex.flatMap { $0.dur.map { model.trans * log(1 / $0) } }
        bgMu = model.background.mu.flatMap { $0 }
        bgIv = model.background.var.flatMap { $0.map { 1 / $0 } }
        bgC = zip(model.background.w, model.background.var).map { w, v in w - 0.5 * v.reduce(0) { $0 + log($1) } }
        front = FrontEnd(model)
        D = Array(repeating: Self.never, count: nE * Q)
        tok = Array(repeating: nil, count: nE * Q)
        keep = Int(keepSeconds * model.fs)
    }

    /// What to call exercise e: its own name, or the planned lift of the same kind.
    private func name(_ e: Int) -> String {
        guard let plan, !plan.contains(where: { $0.name == ex[e].label }) else { return ex[e].label }
        return plan.first { $0.key == ex[e].key }!.name
    }

    /// Feed one sample (at `model.sampleRate`), get what happened.
    public func push(_ s: MotionSample) -> [LiveEvent] {
        let x = front(s)
        t.append(s.t)
        up.append(dot(s.acc, s.gravity) / (norm(s.gravity) + 1e-12))
        if t.count > 2 * keep { t.removeFirst(t.count - keep); up.removeFirst(up.count - keep) }
        count += 1
        if (count - 1) % m.step != 0 || nE == 0 { return [] }
        step(s.t, x)
        return events(s.t)
    }

    private func step(_ now: Double, _ x: [Double]) {
        let d = x.count
        var new = D, nt = tok
        for e in 0..<nE {
            let o = e * Q
            for q in 0..<Q {
                let i = o + q
                new[i] = D[i] + ls[i]
                if q > 0, D[i - 1] + ln[i - 1] > new[i] {
                    new[i] = D[i - 1] + ln[i - 1]
                    var k = tok[i - 1]
                    if k != nil, q == F { k = Token(done: k!.done, starts: Starts(now, nil), n: 1, end: nil) }
                    if k != nil, q == L + 1 { k!.end = now }
                    nt[i] = k
                }
            }
            let loop = D[o + L] + ln[o + L] + m.loop
            if loop > new[o + F] {
                new[o + F] = loop
                nt[o + F] = tok[o + L].map { Token(done: $0.done, starts: Starts(now, $0.starts), n: $0.n + 1, end: nil) }
            }
            if bg + m.enter > new[o] {
                new[o] = bg + m.enter
                nt[o] = Token(done: done, starts: nil, n: 0, end: nil)
            }
        }
        var best = 0
        for e in 1..<max(nE, 1) where D[e * Q + Q - 1] + ln[e * Q + Q - 1] > D[best * Q + Q - 1] + ln[best * Q + Q - 1] { best = e }
        let i = best * Q + Q - 1, out = D[i] + ln[i] + m.leave
        if out > bg, let k = tok[i], let st = k.starts, let end = k.end {
            bg = out; done = Done(k.done, best, st, k.n, end)
        }
        var top = -Double.infinity
        for i in 0..<(nE * Q) {
            var s = logdet[i]
            for c in 0..<d { let z = x[c] - mu[i * d + c]; s += z * z * iv[i * d + c] }
            new[i] -= 0.5 * m.alpha * s
            top = max(top, new[i])
        }
        var ll = [Double](repeating: 0, count: bgC.count)
        for g in bgC.indices {
            var s = 0.0
            for c in 0..<d { let z = x[c] - bgMu[g * d + c]; s += z * z * bgIv[g * d + c] }
            ll[g] = bgC[g] - 0.5 * s
        }
        let mx = ll.max()!
        bg += m.alpha * (mx + log(ll.reduce(0) { $0 + exp($1 - mx) }))
        top = max(top, bg)
        for i in new.indices { new[i] -= top }
        bg -= top
        D = new; tok = nt
    }

    private func edges(_ starts: Starts, _ end: Double) -> [Double] {
        var e = [end - m.lag_s], s: Starts? = starts
        while let k = s { e.append(k.t - m.lag_s); s = k.prev }
        return trimLast(e.reversed())
    }

    private func numbers(_ edges: [Double], _ e: Int) -> [RepMetrics?] {
        let a = lowerBound(t, edges[0] - 4), b = lowerBound(t, edges[edges.count - 1] + 4)
        return repMetrics(t: Array(t[a..<b]), up: Array(up[a..<b]), edges: edges, exercise: ex[e], model: m)
    }

    private func leader() -> Int { D.indices.reduce(0) { D[$1] > D[$0] ? $1 : $0 } }

    private func events(_ now: Double) -> [LiveEvent] {
        var ev: [LiveEvent] = []
        while let r = due.first, now >= r.at {
            due.removeFirst()
            if let q = numbers(edges(r.starts, r.end), r.e).last, let q { ev.append(.speed(t: now, exercise: name(r.e), n: r.n, rep: q)) }
        }
        let i = leader()
        if bg >= D[i] {
            for h in waiting() where now - h.end >= m.hold_s {
                if h.n >= m.min_reps { ev.append(finish(h)) }
                doneUntil = h.end
            }
            phase = .rest(since: sets.last?.end)
            shown = 0
            return ev
        }
        let e = i / Q, q = i % Q
        guard let k = tok[i], q >= F else { phase = .setup(exercise: name(e)); return ev }
        let n = q > L ? k.n : k.n - 1
        phase = .lifting(exercise: name(e), reps: n)
        if n > shown, n >= 1 {
            let (s, end) = q > L ? (k.starts, k.end) : (k.starts?.prev, k.starts?.t)
            if let s, let end {
                ev.append(.rep(t: now, exercise: name(e), n: n, ended: end - m.lag_s))
                due.append((now + m.speed_wait_s, s, end, e, n))
            }
        }
        shown = n
        return ev
    }

    /// Sets on the current best path not announced yet, oldest first.
    private func waiting() -> [Done] {
        var out: [Done] = [], h = done
        while let k = h, k.end > doneUntil { out.append(k); h = k.prev }
        return out.reversed()
    }

    private func finish(_ h: Done) -> LiveEvent {
        let edge = edges(h.starts, h.end), start = edge[0], end = edge[edge.count - 1], label = name(h.e)
        let tempo = zip(edge.dropFirst(), edge).map { $0 - $1 }
        var reps = numbers(edge, h.e)
        flagImplausible(&reps)
        if let p = sets.last, p.exercise == label, ex[h.e].two_sided, p.bouts.count == 1, start - p.end <= m.side_gap_s {
            sets[sets.count - 1].bouts.append(h.n)
            sets[sets.count - 1].reps += reps
            sets[sets.count - 1].tempo += tempo
            sets[sets.count - 1].end = end
            return .setUpdate(sets[sets.count - 1])
        }
        sets.append(LiftSet(exercise: label, key: ex[h.e].key, bouts: [h.n], start: start, end: end,
                            restBefore: sets.last.map { start - $0.end }, tempo: tempo, reps: reps))
        return .set(sets[sets.count - 1])
    }

    /// End of the workout: also take a set that is still waiting for its rest.
    @discardableResult public func finishWorkout() -> [LiftSet] {
        guard nE > 0, !t.isEmpty else { return sets }
        let i = leader(), e = i / Q, q = i % Q
        if D[i] > bg, let k = tok[i], q >= F, let s = k.starts {
            if q > L, let end = k.end { done = Done(k.done, e, s, k.n, end) }
            else if q <= L, let p = s.prev { done = Done(k.done, e, p, k.n - 1, s.t) }   // drop the unfinished rep
            else { done = k.done }
        }
        for h in waiting() {
            if h.n >= m.min_reps { _ = finish(h) }
            doneUntil = max(doneUntil, h.end)
        }
        return sets
    }
}
