// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LiftTelemetryKit",
    platforms: [
        .iOS(.v17),
        .watchOS(.v10),
        .macOS(.v13)
    ],
    products: [
        .library(name: "LiftTelemetryKit", targets: ["LiftTelemetryKit"])
    ],
    targets: [
        .target(name: "LiftTelemetryKit")
    ]
)
