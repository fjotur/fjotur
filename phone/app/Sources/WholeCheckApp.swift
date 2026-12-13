// One screen: run the check (phone/check.c) on the model file in this app's Documents folder, show what it
// says and keep it in a file there, so that it can be read off the phone as it is.
//
// The model file is not part of the app: it is copied into the app's Documents folder ("model.img") from the
// machine that laid the model out.
//
// A run is started by a button, or by how the app is launched: "once", or "minutes 20", after the app's name.
//
// The same model can instead be put to work for the pool ("Join", or launched with "join"): the phone then comes
// to a meeting point as a device (phone/device) and answers what it is asked. Where the meeting point is and the
// secret both ends hold are not part of the app either: they are copied into the app's Library folder
// (fjotur/join.json and fjotur/secret): apart from the model and the reports, and out of the
// phone's backups.

import Combine
import SwiftUI
import UIKit

@main
struct WholeCheckApp: App {
    var body: some Scene {
        WindowGroup { CheckView() }
    }
}

enum Check {
    static var folder: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }
    static var model: URL { folder.appendingPathComponent("model.img") }
    static var kept: URL { folder.appendingPathComponent("report.txt") }

    /// What is there before anything is run.
    static func found() -> String {
        let cores = ProcessInfo.processInfo.activeProcessorCount
        let memory = ProcessInfo.processInfo.physicalMemory >> 20
        // how much more the phone will take: a model that does not fit fills it and leaves a file cut short
        let room = (try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
        let free = room.map { ", \($0 >> 20) MiB free" } ?? ""
        let attributes = try? FileManager.default.attributesOfItem(atPath: model.path)
        guard let size = (attributes?[.size] as? NSNumber)?.int64Value else {
            return "no model here: copy one into this app's Documents folder as model.img\n\(cores) cores, \(memory) MiB\(free)\n"
        }
        return "model.img: \(size >> 20) MiB\n\(cores) cores, \(memory) MiB\(free)\n"
    }

    /// What the app was launched to do without a button: for so many minutes (0 is once), or nothing.
    static func asked(_ said: [String] = ProcessInfo.processInfo.arguments) -> Double? {
        if let at = said.firstIndex(of: "minutes"), at + 1 < said.count, let minutes = Double(said[at + 1]) {
            return minutes
        }
        return said.contains("once") ? 0 : nil
    }

    /// What slows a phone down besides the work: how hot it is, how full the battery, whether it is saving power.
    static func state() -> String {
        let device = UIDevice.current
        let level = device.batteryLevel < 0 ? "battery not told" : "battery \(Int((device.batteryLevel * 100).rounded()))%"
        let fed = device.batteryState == .charging || device.batteryState == .full ? ", plugged in" : ""
        let saving = ProcessInfo.processInfo.isLowPowerModeEnabled ? ", saving power" : ""
        return "\(heat()), \(level)\(fed)\(saving)"
    }

    static func heat() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "cool"
        case .fair: return "warm"
        case .serious: return "hot"
        case .critical: return "too hot"
        @unknown default: return "not told"
        }
    }

    /// One pass of the check with these counts of threads: what it printed.
    static func once(threads: [Int32]) -> String {
        var out = [CChar](repeating: 0, count: 8192)
        let room = out.count
        let failed = threads.withUnsafeBufferPointer { counts in
            whole_check(model.path, counts.baseAddress, Int32(counts.count), &out, room)
        }
        let said = String(cString: out)
        return failed == 0 ? said : said + "the check failed (\(failed))\n"
    }
}

/// The phone as a device of the pool, for as long as the app is on the screen.
final class Pooled {
    static var folder: URL { FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0].appendingPathComponent("fjotur") }
    static var kept: URL { Check.folder.appendingPathComponent("joined.txt") }

    private var joined: Joined?
    private let lines = NSLock()
    private var said: [String] = []   // the latest, for the screen
    private var file: FileHandle?     // all of it, for whoever reads it off the phone
    private var watching: [Any] = []
    private let began = Date()

    /// What it has noted lately, the latest last.
    var notes: String {
        lines.lock(); defer { lines.unlock() }
        return said.joined(separator: "\n") + "\n"
    }

    private func note(_ what: String) {
        let line = String(format: "%7.1f s  %@", Date().timeIntervalSince(began), what)
        lines.lock(); defer { lines.unlock() }
        said.append(line)
        if said.count > 60 { said.removeFirst(said.count - 60) }
        file?.write(Data((line + "\n").utf8))
    }

    /// How the phone is, said when it changes and once a minute: what it computes in a minute depends on it.
    private func watch() {
        let heat = NotificationCenter.default.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) { [weak self] _ in
            self?.note("now \(Check.state())")
        }
        let power = NotificationCenter.default.addObserver(forName: .NSProcessInfoPowerStateDidChange, object: nil, queue: nil) { [weak self] _ in
            self?.note("now \(Check.state())")
        }
        let minute = Timer(timeInterval: 60, repeats: true) { [weak self] _ in self?.note("still \(Check.state())") }
        RunLoop.main.add(minute, forMode: .common)
        watching = [heat, power, minute]
    }

    /// Come to the meeting point the settings name. Says why not, if it cannot even try.
    func join() {
        try? FileManager.default.createDirectory(at: Pooled.folder, withIntermediateDirectories: true)
        var folder = Pooled.folder
        var values = URLResourceValues()
        values.isExcludedFromBackup = true  // the secret does not go into the phone's backups
        try? folder.setResourceValues(values)
        FileManager.default.createFile(atPath: Pooled.kept.path, contents: nil)  // each time it joins, its notes begin again
        file = try? FileHandle(forWritingTo: Pooled.kept)
        watch()
        note("phone: \(ProcessInfo.processInfo.activeProcessorCount) cores, \(ProcessInfo.processInfo.physicalMemory >> 20) MiB, \(Check.state())")
        guard let read = try? Data(contentsOf: Pooled.folder.appendingPathComponent("join.json")),
              let settings = (try? JSONSerialization.jsonObject(with: read)) as? [String: Any],
              let host = settings["host"] as? String, let port = settings["port"] as? Int, let name = settings["name"] as? String,
              let weights = settings["weights"] as? String, (1 ... 65535).contains(port) else {
            return note("no settings: Library/fjotur/join.json is to say host, port, name and weights")
        }
        guard let held = try? String(contentsOf: Pooled.folder.appendingPathComponent("secret"), encoding: .utf8) else {
            return note("no secret: Library/fjotur/secret is to hold the one the meeting point holds; there is no default")
        }
        let secret = held.trimmingCharacters(in: .whitespacesAndNewlines)
        if secret.isEmpty { return note("no secret: Library/fjotur/secret is empty; there is no default") }
        let cores = ProcessInfo.processInfo.activeProcessorCount
        let threads = (settings["threads"] as? [Int]) ?? [cores, cores]
        let share = (settings["memory_gb"] as? Double) ?? Double(ProcessInfo.processInfo.physicalMemory) / Double(1 << 30) / 2
        let memory = Int(share * Double(1 << 30))
        let engine: WholeEngine
        do {
            engine = try WholeEngine(weights: weights, image: Check.model.path, threads: (threads.first ?? cores, threads.last ?? cores))
        } catch {
            return note("no model: \((error as? Refused)?.message ?? "\(error)")")
        }
        note("model \(weights): \(engine.layers) layers, holds \(engine.holds); threads \(threads); \(memory >> 20) MiB for the pool")
        let most = 1 << 30
        let key = Link.key(of: secret)
        let through = Through(host: host, port: UInt16(port), identity: name, key: key, mostPayload: most)
        let device = Device(name: name, engine: engine, memory: memory, clock: { Date().timeIntervalSince1970 }, ask: through.ask)
        let answers = Answers(device: device, allowed: [weights], note: { [weak self] in self?.note($0) })
        let joined = Joined(host: host, port: UInt16(port), key: key, name: name, machine: settings["machine"] as? String, answers: answers,
                            mostPayload: most, note: { [weak self] in self?.note($0) })
        note("coming to \(host):\(port) as \(name)")
        joined.start()
        self.joined = joined
    }

    var isJoined: Bool { joined != nil }
}

struct CheckView: View {
    @State private var report = Check.found()
    @State private var running = false
    @State private var pooled = Pooled()
    private let tick = Timer.publish(every: 2, on: .main, in: .common).autoconnect()

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                Text(report)
                    .font(.system(.footnote, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            HStack {
                Button("Once") { run(minutes: 0) }
                Button("For 20 minutes") { run(minutes: 20) }
                Button("Join") { join() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(running)
        }
        .padding()
        .onAppear {
            UIDevice.current.isBatteryMonitoringEnabled = true
            if running { return }
            if ProcessInfo.processInfo.arguments.contains("join") {
                join()
            } else if let minutes = Check.asked() {
                run(minutes: minutes)
            }
        }
        .onReceive(tick) { _ in
            if pooled.isJoined { report = Check.found() + "joined; \(Check.state())\n" + pooled.notes }
        }
    }

    /// Put the model to work for the pool, until the app is closed.
    func join() {
        running = true
        UIApplication.shared.isIdleTimerDisabled = true  // the screen stays on for as long as it is joined
        DispatchQueue.global(qos: .userInitiated).async {
            pooled.join()
            let now = Check.found() + pooled.notes
            DispatchQueue.main.async { report = now }
        }
    }

    /// Run the check once, or again and again for so many minutes (how it goes once the phone is warm).
    func run(minutes: Double) {
        running = true
        UIApplication.shared.isIdleTimerDisabled = true  // the screen stays on: an app off the screen is stopped
        let cores = Int32(ProcessInfo.processInfo.activeProcessorCount)
        DispatchQueue.global(qos: .userInitiated).async {
            let began = Date()
            var said = Check.found()
            // the last run's report goes at once: whoever reads the file must not take that run's end for this one's
            try? said.write(to: Check.kept, atomically: true, encoding: .utf8)
            repeat {
                let at = Date().timeIntervalSince(began) / 60
                said += String(format: "-- %.1f min, %@\n", at, Check.state()) + Check.once(threads: cores > 2 ? [2, cores] : [cores])
                try? said.write(to: Check.kept, atomically: true, encoding: .utf8)
                let now = said
                DispatchQueue.main.async { report = now }
            } while Date().timeIntervalSince(began) < minutes * 60
            said += String(format: "-- done after %.1f min, %@\n", Date().timeIntervalSince(began) / 60, Check.state())
            try? said.write(to: Check.kept, atomically: true, encoding: .utf8)
            let last = said
            DispatchQueue.main.async {
                report = last
                running = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
        }
    }
}
