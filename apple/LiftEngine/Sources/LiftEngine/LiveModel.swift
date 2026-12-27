import Foundation

/// The model file written by `python -m vbt.live export`: your exercises as rep models,
/// a background model of everything else you do in the gym, and every constant the tracker needs.
public struct LiveModel: Decodable, Sendable {
    public struct Filter: Decodable, Sendable { let b: [Double], a: [Double], zi: [Double] }
    struct Filters: Decodable, Sendable { let front_lp3: Filter, lp6: Filter }
    struct Background: Decodable, Sendable { let w: [Double], mu: [[Double]], `var`: [[Double]] }
    public struct Exercise: Decodable, Sendable {
        public let label: String
        /// Kind of lift ("bench", "pushdown", ...). Lifts of one kind look alike on the wrist.
        public let key: String
        public let n_sets: Int
        public let two_sided: Bool
        public let wrist_visible: Bool
        /// False where the wrist mostly turns (curls, pushdowns): those get a tempo, not a speed.
        public let has_speed: Bool
        let concentric_up: Bool
        let mu: [[Double]], `var`: [[Double]], dur: [Double]
    }

    let fs: Double, step: Int, phases: Int, edge_states: Int
    let alpha: Double, enter: Double, leave: Double, loop: Double, trans: Double
    let min_reps: Int, hold_s: Double, side_gap_s: Double
    let lag_s: Double, speed_wait_s: Double, tau_s: Double
    let filters: Filters
    let background: Background
    public let exercises: [Exercise]

    public init(json: Data) throws { self = try JSONDecoder().decode(LiveModel.self, from: json) }
    /// Samples per second the tracker expects.
    public var sampleRate: Double { fs }
}
