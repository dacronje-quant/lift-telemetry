// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "LiftEngine",
    platforms: [.watchOS(.v10), .iOS(.v17), .macOS(.v13)],
    products: [.library(name: "LiftEngine", targets: ["LiftEngine"])],
    targets: [
        .target(name: "LiftEngine"),
        .executableTarget(name: "liftreplay", dependencies: ["LiftEngine"]),
        .testTarget(name: "LiftEngineTests", dependencies: ["LiftEngine"], resources: [.copy("Fixtures")]),
    ]
)
