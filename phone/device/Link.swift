// The connections (docs/wire.md, sections 2 and 4): encrypted with a key both ends hold, opened by the device
// to a meeting point, kept waiting there for requests. The device opens no port.
//
// Apple's Network.framework does the encryption (TLS 1.2 with a pre-shared key), so no library comes along.

import CryptoKit
import Foundation
import Network

/// One encrypted connection, with frames in both directions. Everything that arrives goes through one
/// buffer: bytes that come while this end is the one talking are seen (``stirred``), not lost.
final class Link {
    private static let queue = DispatchQueue(label: "fjotur.links", attributes: .concurrent)
    private static let held = 4 << 20  // bytes kept waiting to be read before more are asked for

    private let connection: NWConnection
    private let gate = NSCondition()
    private var buffer = Data()
    private var over: String?  // why nothing more will come
    private var ready = false
    private var receiving = false
    private var wanted = 0

    /// The key both ends hold: the secret's SHA-256.
    static func key(of secret: String) -> Data { Data(SHA256.hash(data: Data(secret.utf8))) }

    init(host: String, port: UInt16, identity: String, key: Data) {
        let tls = NWProtocolTLS.Options()
        let shared = key.withUnsafeBytes { DispatchData(bytes: $0) }
        let who = Data(identity.utf8).withUnsafeBytes { DispatchData(bytes: $0) }
        sec_protocol_options_add_pre_shared_key(tls.securityProtocolOptions, shared as __DispatchData, who as __DispatchData)
        sec_protocol_options_set_min_tls_protocol_version(tls.securityProtocolOptions, .TLSv12)
        sec_protocol_options_set_max_tls_protocol_version(tls.securityProtocolOptions, .TLSv12)  // the pre-shared key is for TLS 1.2
        // The key agreed afresh per connection, authenticated by the shared key: not in the system's own list.
        if let suite = tls_ciphersuite_t(rawValue: 0xCCAC) { sec_protocol_options_append_tls_ciphersuite(tls.securityProtocolOptions, suite) }
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true  // a token goes out as soon as it is written
        tcp.connectionTimeout = 30
        connection = NWConnection(host: NWEndpoint.Host(host), port: NWEndpoint.Port(rawValue: port)!, using: NWParameters(tls: tls, tcp: tcp))
    }

    /// Connect and shake hands, or say why not.
    func open(within seconds: TimeInterval) throws {
        connection.stateUpdateHandler = { [self] state in
            gate.lock()
            switch state {
            case .ready: ready = true
            case .failed(let error): over = over ?? "\(error)"
            case .waiting(let error): over = over ?? "\(error)"  // not there, or will not have us: whoever opens tries again
            case .cancelled: over = over ?? "closed here"
            default: break
            }
            gate.broadcast()
            gate.unlock()
        }
        connection.start(queue: Link.queue)
        let until = Date().addingTimeInterval(seconds)
        gate.lock()
        while !ready && over == nil { if !gate.wait(until: until) { break } }
        let failed = ready ? nil : (over ?? "no answer in \(Int(seconds)) s")
        gate.unlock()
        if let failed = failed {
            close()
            throw Ended(why: failed)
        }
        more()
    }

    private func more() {
        gate.lock()
        if receiving || over != nil || buffer.count >= max(Link.held, wanted) {
            gate.unlock()
            return
        }
        receiving = true
        gate.unlock()
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 18) { [self] data, _, complete, error in
            gate.lock()
            receiving = false
            if let data = data, !data.isEmpty { buffer.append(data) }
            if let error = error { over = over ?? "\(error)" } else if complete { over = over ?? "the other end closed the connection" }
            gate.broadcast()
            gate.unlock()
            more()
        }
    }

    /// Exactly so many bytes; without ``within``, however long they take to come.
    func exactly(_ count: Int, within seconds: TimeInterval?) throws -> Data {
        let until = seconds.map { Date().addingTimeInterval($0) }
        gate.lock()
        wanted = count
        gate.unlock()
        more()
        gate.lock()
        while buffer.count < count {
            if let over = over {
                gate.unlock()
                throw Ended(why: over)
            }
            if let until = until {
                if !gate.wait(until: until) && buffer.count < count {
                    gate.unlock()
                    throw Ended(why: "what was being sent did not arrive in time")
                }
            } else {
                gate.wait()
            }
        }
        let start = buffer.startIndex
        let taken = buffer.subdata(in: start ..< start + count)
        buffer = buffer.subdata(in: start + count ..< buffer.endIndex)
        wanted = 0
        gate.unlock()
        more()
        return taken
    }

    private func put(_ data: Data, within seconds: TimeInterval) throws {
        let done = DispatchSemaphore(value: 0)
        var failure: NWError?
        connection.send(content: data, completion: .contentProcessed { error in
            failure = error
            done.signal()
        })
        if done.wait(timeout: .now() + seconds) == .timedOut {
            close()
            throw Ended(why: "it could not be sent in time")
        }
        if let failure = failure { throw Ended(why: "\(failure)") }
    }

    /// Has the other end closed, or said something while this end was the one talking? Does not wait.
    var stirred: Bool {
        gate.lock(); defer { gate.unlock() }
        return over != nil || !buffer.isEmpty
    }

    func send(_ message: [String: Any], within seconds: TimeInterval = 30) throws { try put(try Wire.frame(message), within: seconds) }

    /// The next message. ``idle``: how long to wait for it to begin (nil: for as long as it takes); once it has
    /// begun, the rest is to arrive within ``within``.
    func receive(mostPayload: Int, idle: TimeInterval? = nil, within seconds: TimeInterval = 30) throws -> Any {
        let head = try exactly(12, within: idle)
        return try Wire.read(mostPayload: mostPayload, head: head) { try exactly($0, within: seconds) }
    }

    func close() { connection.cancel() }
}

/// How another device is reached: through the meeting point, by its name (docs/wire.md, section 4.4).
final class Through {
    private let host: String, port: UInt16, identity: String, key: Data, mostPayload: Int

    init(host: String, port: UInt16, identity: String, key: Data, mostPayload: Int) {
        self.host = host; self.port = port; self.identity = identity; self.key = key; self.mostPayload = mostPayload
    }

    /// One request to the device of that name: what it answered, or its refusal.
    func ask(_ name: String, _ op: String, _ args: [String: Any]) throws -> Any {
        let link = Link(host: host, port: port, identity: identity, key: key)
        defer { link.close() }
        do {
            try link.open(within: 30)
            try link.send(["to": name])
            let met = try link.receive(mostPayload: mostPayload, idle: 30)
            guard let reached = met as? [String: Any], reached["ok"] != nil else {
                throw Refused.transport(((met as? [String: Any])?["message"] as? String) ?? "the meeting point did not find \(name)")
            }
            try link.send(["op": op, "args": args])
            let said = try link.receive(mostPayload: mostPayload, idle: op == "run" ? 30 : 1800)
            guard let answer = said as? [String: Any] else { throw Refused.transport("\(name) answered with something that is not an answer") }
            if let kind = answer["error"] as? String {
                let known: Set = ["AgentError", "EngineError", "NotOffered", "NotImplementedError", "TransportError"]
                throw Refused(kind: known.contains(kind) ? kind : "TransportError", message: (answer["message"] as? String) ?? "")
            }
            guard let result = answer["ok"] else { throw Refused.transport("\(name) answered with something that is not an answer") }
            return result
        } catch let ended as Ended {
            throw Refused.transport("\(name): \(ended.why)")
        } catch let wrong as WireError {
            throw Refused.transport("\(name): \(wrong)")
        }
    }
}

/// The device at a meeting point: so many connections kept open and waiting there, each answering what comes
/// over it, another opened whenever one of them takes its first request.
final class Joined {
    let instance: String  // this process, as apart from another that says the same name

    private let host: String, port: UInt16, key: Data, name: String, machine: String?, spare: Int, mostPayload: Int
    private let answers: Answers
    private let note: (String) -> Void
    private let gate = NSCondition()
    private var waiting = 0
    private var closed = false
    private var links: [ObjectIdentifier: Link] = [:]

    init(host: String, port: UInt16, key: Data, name: String, machine: String?, answers: Answers, spare: Int = 3, mostPayload: Int,
         note: @escaping (String) -> Void) {
        self.host = host; self.port = port; self.key = key; self.name = name; self.machine = machine; self.answers = answers
        self.spare = spare; self.mostPayload = mostPayload; self.note = note
        instance = (0 ..< 8).map { _ in String(format: "%02x", UInt8.random(in: 0 ... 255)) }.joined()
    }

    private func thread(_ body: @escaping () -> Void) {
        let thread = Thread(block: body)
        thread.stackSize = 4 << 20
        thread.start()
    }

    func start() {
        thread { [self] in
            while true {
                gate.lock()
                while !closed && waiting >= spare { gate.wait(until: Date().addingTimeInterval(1)) }
                if closed {
                    gate.unlock()
                    return
                }
                waiting += 1  // counted before it is open, so that only as many are opened as are missing
                gate.unlock()
                thread { [self] in come() }
            }
        }
    }

    func stop() {
        gate.lock()
        closed = true
        let open = Array(links.values)
        gate.broadcast()
        gate.unlock()
        for link in open { link.close() }
    }

    private func noLongerWaiting() {
        gate.lock()
        waiting -= 1
        gate.broadcast()
        gate.unlock()
    }

    private var said: [String: Int] = [:]

    /// Told once per kind of trouble, then every hundredth time: a point that is not there is asked every second.
    private func trouble(_ what: String) {
        gate.lock()
        said[what, default: 0] += 1
        let times = said[what]!
        gate.unlock()
        if times == 1 || times % 100 == 0 { note("\(what)" + (times > 1 ? " (\(times) times)" : "")) }
    }

    private func come() {
        let link = Link(host: host, port: port, identity: name, key: key)
        do {
            try link.open(within: 30)
            var hello: [String: Any] = ["hello": name, "id": instance, "wire": Wire.version, "wire_oldest": Wire.oldest, "ops": Wire.ops]
            if let machine = machine { hello["machine"] = machine }
            try link.send(hello)
        } catch {
            trouble("could not come to the meeting point: \((error as? Ended)?.why ?? "\(error)")")
            link.close()
            Thread.sleep(forTimeInterval: 1)  // the meeting point is not there yet, or will not have us: try again shortly
            noLongerWaiting()
            return
        }
        gate.lock()
        if closed {
            gate.unlock()
            link.close()
            noLongerWaiting()
            return
        }
        links[ObjectIdentifier(link)] = link
        let first = said["came"] == nil
        said["came"] = 1
        gate.unlock()
        if first { note("came to the meeting point as \(name)") }
        var counted = true  // as waiting, until its first request
        var turnedAway = false
        do {
            while true {
                let request = try link.receive(mostPayload: mostPayload)
                if let refused = (request as? [String: Any])?["refused"] {  // the meeting point will not have us
                    trouble("refused: \(refused)")
                    Thread.sleep(forTimeInterval: 3)
                    turnedAway = true
                    break
                }
                if counted {
                    counted = false
                    noLongerWaiting()
                }
                try answers.answer(request, send: { try link.send($0) }, stirred: { link.stirred })
            }
        } catch {
            // The caller went away or sent something that is not a request: the connection is dropped.
        }
        if counted {
            if !closed && !turnedAway { Thread.sleep(forTimeInterval: 1) }  // it ended before any request came: not opened again at once
            noLongerWaiting()
        }
        gate.lock()
        links[ObjectIdentifier(link)] = nil
        gate.unlock()
        link.close()
    }
}
