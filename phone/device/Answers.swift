// What is answered to a request (docs/wire.md, sections 4.3, 4.5 and 6): the request as it was read, the
// device asked, and the answer or the refusal sent back. Nothing here knows what carries the frames.

import Foundation

/// An argument missing or of the wrong kind.
struct Malformed: Error {
    let said: String
}

/// The connection is no longer of use: the caller went away, or said something while it was being answered.
struct Ended: Error {
    let why: String
}

final class Answers {
    private let device: Device
    private let allowed: Set<String>
    private let note: (String) -> Void

    /// ``allowed``: the only weights a request may name. ``note``: told what was asked and how it went.
    init(device: Device, allowed: Set<String>, note: @escaping (String) -> Void) {
        self.device = device; self.allowed = allowed; self.note = note
    }

    /// Answer one request through ``send``. ``stirred`` says whether the caller has gone or spoken since.
    /// Throws when the connection is to be dropped: what arrived is not a request, or it cannot be sent to.
    func answer(_ message: Any, send: ([String: Any]) throws -> Void, stirred: () -> Bool) throws {
        guard let request = message as? [String: Any], let op = request["op"] as? String else { throw WireError("not a request") }
        let began = Date()
        var went = "ok"
        defer { note(String(format: "%@ %.0f ms %@", op, Date().timeIntervalSince(began) * 1000, went)) }
        do {
            guard let args = (request["args"] ?? [String: Any]()) as? [String: Any] else { throw Refused.agent("request is not well formed") }
            let named = (args["weights"] as? String).map { [$0] } ?? []
            for weights in named + Wire.weights(in: request) where !allowed.contains(weights) {
                throw Refused.agent("weights not allowed on this device: \(weights)")
            }
            if op == "generate" {
                var sent = 0
                let read = "read \((args["tokens"] as? [Any])?.count ?? 0), "
                do {
                    try write(args, send, stirred, &sent)
                    went = read + "wrote \(sent)"
                } catch let ended as Ended {
                    went = read + "wrote \(sent), then: \(ended.why)"
                    throw ended
                }
                return
            }
            let answer: Any
            do {
                answer = try call(op, args)
            } catch let wrong as Malformed {
                throw Refused.agent("request is not well formed: \(wrong.said)")
            }
            if op == "run" {  // how much it read: what a pass costs goes by that
                went = "ok, read \((args["tokens"] as? [Any])?.count ?? (args["hidden"] as? Numbers)?.shape.dropFirst().first ?? 0)"
            }
            do {
                try send(["ok": answer])
            } catch let wrong as WireError {  // nothing of it has gone out: the caller is told, and the connection is as it was
                throw Refused.agent("\(device.name) cannot send its answer (\(op)): \(wrong)")
            }
        } catch let refused as Refused {
            went = "\(refused.kind): \(refused.message)"
            // A device this one was to hand on to could not be reached: the caller's connection to this one is fine.
            let message = refused.kind == "TransportError" ? "\(device.name) could not reach a peer: \(refused.message)" : refused.message
            try send(["error": refused.kind, "message": message])
        }
    }

    // -- arguments

    private func whole(_ args: [String: Any], _ name: String) throws -> Int {
        guard let value = Wire.whole(args[name]) else { throw Malformed(said: "\(name) is a whole number") }
        return value
    }

    private func whole(_ args: [String: Any], _ name: String, or fallback: Int) throws -> Int {
        args[name] == nil ? fallback : try whole(args, name)
    }

    private func text(_ args: [String: Any], _ name: String) throws -> String {
        guard let value = args[name] as? String else { throw Malformed(said: "\(name) is text") }
        return value
    }

    private func ref(_ args: [String: Any], _ name: String = "ref") throws -> Ref {
        guard let value = args[name] as? Ref else { throw Malformed(said: "\(name) is a chunk") }
        return value
    }

    private func refOrNone(_ args: [String: Any]) throws -> Ref? { Wire.isNull(args["ref"]) ? nil : try ref(args) }

    private func tokens(_ value: Any?, _ name: String) throws -> [Int] {
        guard let list = value as? [Any] else { throw Malformed(said: "\(name) is a list of whole numbers") }
        return try list.map {
            guard let token = Wire.whole($0) else { throw Malformed(said: "\(name) is a list of whole numbers") }
            return token
        }
    }

    private func sampling(_ args: [String: Any]) throws -> Sampling {
        if args["sampling"] == nil { return Sampling() }
        guard let value = args["sampling"] as? Sampling else { throw Malformed(said: "sampling says how a token is chosen") }
        return value
    }

    private func named(_ value: Any?, _ what: String) throws -> (String, Ref) {
        guard let pair = value as? [Any], pair.count == 2, let name = pair[0] as? String, let ref = pair[1] as? Ref else {
            throw Malformed(said: "\(what) is a device's name and a chunk")
        }
        return (name, ref)
    }

    // -- requests answered at once

    private func call(_ op: String, _ args: [String: Any]) throws -> Any {
        switch op {
        case "run":
            let known: Set = ["chunk_id", "ref", "job", "tokens", "hidden", "rewind", "last", "sampling", "with_scores", "then", "at"]
            if let extra = args.keys.sorted().first(where: { !known.contains($0) }) { throw Malformed(said: "a pass takes nothing called \(extra)") }
            guard let then = (args["then"] ?? [Any]()) as? [Any] else { throw Malformed(said: "then is a list") }
            var hidden: Numbers? = nil
            if !Wire.isNull(args["hidden"]) {
                guard let given = args["hidden"] as? Numbers else { throw Malformed(said: "hidden is an array") }
                hidden = given
            }
            var withScores = false
            if let asked = args["with_scores"] {
                guard let truth = Wire.truth(asked) else { throw Malformed(said: "with_scores is true or false") }
                withScores = truth
            }
            return try device.run(try text(args, "chunk_id"), try ref(args), try text(args, "job"),
                                  tokens: Wire.isNull(args["tokens"]) ? nil : try tokens(args["tokens"], "tokens"), hidden: hidden,
                                  rewind: try whole(args, "rewind", or: 0), last: try whole(args, "last", or: 1), sampling: try sampling(args),
                                  withScores: withScores, then: try then.map { try named($0, "each of then") },
                                  at: Wire.isNull(args["at"]) ? nil : try whole(args, "at"))
        case "assign":
            guard let slots = args["slots"] as? [Any], let rows = slots as? [Slot] else { throw Malformed(said: "slots is a list of rows") }
            try device.assign(rows)
            return NSNull()
        case "cancel":
            device.cancel(try text(args, "chunk_id"))
            return NSNull()
        case "rewind":
            try device.rewind(try ref(args), try text(args, "job"), try whole(args, "tokens"))
            return NSNull()
        case "stop":
            device.stop(try text(args, "job"), try refOrNone(args))
            return NSNull()
        case "tokens_read":
            return try device.tokensRead(try ref(args), try text(args, "job"))
        case "export_state":
            return try device.exportState(try ref(args), try text(args, "job"))
        case "import_state":
            guard let state = args["state"] as? JobState else { throw Malformed(said: "state is what a chunk remembers of a job") }
            try device.importState(try ref(args), try text(args, "job"), state)
            return NSNull()
        case "give_state":
            let asJob: String? = Wire.isNull(args["as_job"]) ? nil : try text(args, "as_job")
            return try device.giveState(try ref(args), try text(args, "job"), to: try named(args["to"], "to"), asJob: asJob)
        case "drop":
            var stop = false
            if let asked = args["stop"], !Wire.isNull(asked) {
                guard let truth = Wire.truth(asked) else { throw Malformed(said: "stop is true or false") }
                stop = truth
            }
            try device.drop(try text(args, "job"), try refOrNone(args), stop: stop)
            return NSNull()
        case "idle":
            var wait = 30.0
            if let asked = args["wait"] {
                guard let seconds = Wire.number(asked) else { throw Malformed(said: "wait is a number of seconds") }
                wait = seconds
            }
            return device.idle(try text(args, "job"), try refOrNone(args), wait)
        case "size_of":
            guard let listed = args["refs"] as? [Any], let refs = listed as? [Ref] else { throw Malformed(said: "refs is a list of chunks") }
            return try device.sizeOf(refs)
        case "numerics":
            return try device.numerics(try ref(args))
        case "table":
            return device.rows()
        case "live":
            return device.live()
        case "time_layers":
            guard let options = (args["options"] ?? [String: Any]()) as? [String: Any] else { throw Malformed(said: "options is a table") }
            return try device.timeLayers(weights: try text(args, "weights"), totalLayers: try whole(args, "total_layers"),
                                         layers: Wire.isNull(options["layers"]) ? nil : try whole(options, "layers"),
                                         repeats: try whole(options, "repeats", or: 8), warmup: try whole(options, "warmup", or: 2))
        case "settled_since":
            return device.settledSince(try whole(args, "seq", or: 0), try whole(args, "limit", or: 5000))
        case "time_concurrency":
            throw Refused.notImplemented("\(device.name) does not time itself writing several jobs at once")
        case "train_step", "evaluate", "apply_update":
            throw Refused.agent("the engine of \(device.name) does not train")  // as the whole-number engine says it everywhere
        default:
            throw Refused.notImplemented("unknown request: \(op)")  // its own kind, not a text to read (docs/wire.md, section 9.5)
        }
    }

    // -- a job writing: an answer of many frames

    /// ``sent`` counts the tokens that went out, however it ends.
    private func write(_ args: [String: Any], _ send: ([String: Any]) throws -> Void, _ stirred: () -> Bool, _ sent: inout Int) throws {
        let stream: Stream
        do {
            var stop = Set<Int>()
            if let asked = args["stop"], !Wire.isNull(asked) { stop = Set(try tokens(asked, "stop")) }
            stream = try device.generate(try text(args, "chunk_id"), try ref(args), try text(args, "job"), tokens: try tokens(args["tokens"], "tokens"),
                                         most: try whole(args, "max_tokens"), sampling: try sampling(args), stop: stop,
                                         at: Wire.isNull(args["at"]) ? nil : try whole(args, "at"))
        } catch let wrong as Malformed {
            throw Refused.agent("request is not well formed: \(wrong.said)")
        }
        defer { stream.close() }  // a caller that went away gives the seat back
        while let token = try stream.next() {
            try send(["token": token])
            sent += 1
            if stirred() { throw Ended(why: "nobody is listening, so the rest is not written") }
        }
        try send(["end": true])
    }
}
