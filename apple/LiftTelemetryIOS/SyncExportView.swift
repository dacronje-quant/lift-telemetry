import LiftTelemetryKit
import SwiftUI
import UniformTypeIdentifiers

/// Posts the session JSON unchanged as the request body.
/// The app's Info.plist needs NSLocalNetworkUsageDescription, and
/// NSAppTransportSecurity > NSAllowsLocalNetworking = YES for plain HTTP on the LAN.
struct SessionUploader {
    enum UploadError: LocalizedError {
        case invalidHost
        case rejected(Int, String)

        var errorDescription: String? {
            switch self {
            case .invalidHost: "Enter the Mac's IP address, for example 192.168.1.20"
            case .rejected(let code, let body): "Server returned \(code). \(body)"
            }
        }
    }

    let host: String

    func upload(_ file: URL) async throws {
        var components = URLComponents()
        components.scheme = "http"
        components.host = host.trimmingCharacters(in: .whitespacesAndNewlines)
        components.port = 8765
        components.path = "/api/sessions/ingest"
        guard components.host?.isEmpty == false, let url = components.url else {
            throw UploadError.invalidHost
        }

        var request = URLRequest(url: url, timeoutInterval: 15)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let (data, response) = try await URLSession.shared.upload(for: request, fromFile: file)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            throw UploadError.rejected(code, String(decoding: data.prefix(200), as: UTF8.self))
        }
    }
}

struct SyncExportView: View {
    @Environment(WatchConnectivityBridge.self) private var bridge
    @AppStorage("macHost") private var macHost = ""
    @AppStorage("uploadedSessionIDs") private var uploadedIDs = ""
    @State private var showsImporter = false
    @State private var isUploading = false
    @State private var uploadStatus: String?

    private var uploaded: Set<String> { Set(uploadedIDs.split(separator: ",").map(String.init)) }
    private var pending: [StoredSession] {
        bridge.sessions.filter { !uploaded.contains($0.id.uuidString) }
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Profile") {
                    LabeledContent("Status", value: bridge.profile == nil ? "Not imported" : "Imported")
                    if let count = bridge.profile?.exercises?.count {
                        LabeledContent("Exercises", value: "\(count)")
                    }
                    Button("Import profile_bundle.json", systemImage: "square.and.arrow.down") {
                        showsImporter = true
                    }
                    Button("Push to Watch", systemImage: "applewatch") { bridge.pushProfile() }
                        .disabled(bridge.profile == nil || !bridge.isWatchAppInstalled)
                    if let message = bridge.statusMessage {
                        Text(message).font(.footnote).foregroundStyle(.secondary)
                    }
                }

                Section {
                    TextField("Mac IP address", text: $macHost)
                        .keyboardType(.numbersAndPunctuation)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Button {
                        Task { await upload(pending) }
                    } label: {
                        HStack {
                            Label("Upload \(pending.count) New", systemImage: "arrow.up.circle")
                            if isUploading {
                                Spacer()
                                ProgressView()
                            }
                        }
                    }
                    .disabled(isUploading || macHost.isEmpty || pending.isEmpty)
                    if let uploadStatus {
                        Text(uploadStatus).font(.footnote).foregroundStyle(.secondary)
                    }
                } header: {
                    Text("Mac Upload")
                } footer: {
                    Text("Sends to port 8765 over unencrypted HTTP. Use a trusted network.")
                }

                Section("Sessions") {
                    if bridge.sessions.isEmpty {
                        Text("No sessions received").foregroundStyle(.secondary)
                    } else {
                        ShareLink(items: bridge.sessions.map(\.url)) {
                            Label("Share All", systemImage: "square.and.arrow.up.on.square")
                        }
                    }
                    ForEach(bridge.sessions) { session in
                        sessionRow(session)
                    }
                }
            }
            .navigationTitle("Sync & Export")
            .fileImporter(isPresented: $showsImporter, allowedContentTypes: [.json]) { result in
                do {
                    try bridge.importProfile(from: result.get())
                } catch {
                    bridge.statusMessage = "Import failed: \(error.localizedDescription)"
                }
            }
        }
    }

    private func sessionRow(_ session: StoredSession) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(session.record.startedAt, format: .dateTime.month().day().hour().minute())
                    .font(.headline)
                Text("\(session.record.sets.count) sets · \(session.record.title)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            ShareLink(item: session.url) {
                Image(systemName: "square.and.arrow.up")
            }
        }
    }

    private func uploadPending(_ sessions: [StoredSession]) async {
        isUploading = true
        defer { isUploading = false }
        guard let url = URL(string: "http://\(macHost):8765/api/sessions/ingest") else {
            uploadStatus = "Invalid host."
            return
        }
        var uploaded = 0
        for session in sessions {
            let boundary = "Boundary-\(UUID().uuidString)"
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
            var body = Data()
            if let csvData = try? Data(contentsOf: session.url) {
                body.append(Data("--\(boundary)\r\n".utf8))
                body.append(Data("Content-Disposition: form-data; name=\"sensor\"; filename=\"\(session.url.lastPathComponent)\"\r\n".utf8))
                body.append(Data("Content-Type: application/octet-stream\r\n\r\n".utf8))
                body.append(csvData)
                body.append(Data("\r\n".utf8))
            }
            if let logData = try? JSONEncoder().encode(session.record) {
                body.append(Data("--\(boundary)\r\n".utf8))
                body.append(Data("Content-Disposition: form-data; name=\"log\"; filename=\"log.json\"\r\n".utf8))
                body.append(Data("Content-Type: application/json\r\n\r\n".utf8))
                body.append(logData)
                body.append(Data("\r\n".utf8))
            }
            body.append(Data("--\(boundary)--\r\n".utf8))
            do {
                let (_, resp) = try await URLSession.shared.upload(for: req, from: body)
                if let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) {
                    uploaded += 1
                }
            } catch {
                uploadStatus = "Upload failed: \(error.localizedDescription)"
                return
            }
        }
        uploadStatus = "Uploaded \(uploaded)/\(sessions.count) session(s)."
    }
}

