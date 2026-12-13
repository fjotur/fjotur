// How the contract's data crosses a connection (docs/wire.md, sections 3 and 5): a frame is a JSON description
// and then the raw bytes of every array it mentions. What is read is checked before it is believed: sizes
// against a cap, array number types against a short list, each array's byte count against its shape.

import Foundation

struct WireError: Error, CustomStringConvertible {
    let description: String
    init(_ said: String) { description = said }
}

struct Part: Hashable {
    var first: Int
    var last: Int?
    var readsTokens: Bool
    var givesScores: Bool
}

struct Ref: Hashable {
    var weights: String
    var part: Part
    var quantization = ""
    var computeDtype = ""
    var version = "base"
}

struct Sampling {
    var temperature: Double = 0
    var seed: Int? = nil
}

/// An array: its numbers are bytes, little-endian, the last dimension changing fastest.
struct Numbers {
    var shape: [Int]
    var dtype: String
    var data: Data
}

struct Output {
    var hidden: Numbers?
    var tokens: [Int]
    var scores: Numbers?
    var read: Int
}

struct LayerKept {
    var keys: Numbers
    var values: Numbers
}

struct JobState {
    var read: Int
    var layers: [(Int, LayerKept)]
    var weights: String
    var quantization: String
    var computeDtype: String
    var version: String

    var bytes: Int { layers.reduce(0) { $0 + $1.1.keys.data.count + $1.1.values.data.count } }
}

struct Slot {
    var name: String
    var seats: Int
    var memory: Int?
    var batch: Bool
    var chunks: [Ref]
    var writable: [Ref]
    var room: Int? = nil  // positions a job started in this row may fill at most; nil: the device's own default
}

struct Settled {
    var chunkID: String
    var job: String
    var kind: String
    var started: Double
    var finished: Double
    var outcome: String
    var tokens: Int
    var read: Int
    var firstToken: Double?
    var seq: Int
}

/// An update of training, which this device does not do: only whose weights it names is kept.
struct Update {
    var weights: String
}

/// A table whose keys are not plain strings.
struct Pairs {
    var items: [(Any, Any)]
}

enum Wire {
    static let version = 1  // the newest version of the protocol this device speaks (docs/wire.md, section 9.5)
    static let oldest = 1  // and the oldest
    /// The requests this device answers (an answer may be a refusal of its own: training, timing several jobs at once),
    /// said in its hello so that a caller sends nothing else. ``loading`` is not among them: this device does not say
    /// how far a load has come.
    static let ops = ["generate", "run", "assign", "cancel", "rewind", "stop", "tokens_read", "export_state", "import_state",
                      "give_state", "drop", "idle", "size_of", "numerics", "table", "live", "time_layers", "settled_since",
                      "time_concurrency", "train_step", "evaluate", "apply_update"]
    static let mostDescription = 4 << 20
    static let itemBytes = ["float16": 2, "bfloat16": 2, "float32": 4, "int16": 2, "int32": 4, "int64": 8, "uint32": 4, "bool": 1]
    static let mostSeed = 1 << 53

    // -- what a JSON value is

    private static func isTruth(_ number: NSNumber) -> Bool { CFGetTypeID(number) == CFBooleanGetTypeID() }

    /// A whole number written as one (4, not 4.0 and not true).
    static func whole(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, !isTruth(number), !CFNumberIsFloatType(number) else { return nil }
        return number.intValue
    }

    static func number(_ value: Any?) -> Double? {
        guard let number = value as? NSNumber, !isTruth(number) else { return nil }
        return number.doubleValue
    }

    static func truth(_ value: Any?) -> Bool? {
        guard let number = value as? NSNumber, isTruth(number) else { return nil }
        return number.boolValue
    }

    static func isNull(_ value: Any?) -> Bool { value == nil || value is NSNull }

    static func orNull(_ value: Any?) -> Any { value ?? NSNull() }

    // -- reading

    /// The description as values: every object that says what it is (``$``) becomes that.
    static func unpack(_ value: Any, _ payload: Data) throws -> Any {
        if let list = value as? [Any] { return try list.map { try unpack($0, payload) } }
        guard let object = value as? [String: Any] else { return value }
        guard let said = object["$"] else { return try object.mapValues { try unpack($0, payload) } }
        guard let kind = said as? String else { throw WireError("unknown kind of value") }

        func field(_ name: String) throws -> Any {
            guard let found = object[name] else { throw WireError("a \(kind) without \(name)") }
            return found
        }
        func fixed(_ count: Int) throws -> [Any] {
            guard let list = object["v"] as? [Any], list.count == count else { throw WireError("a \(kind) holds \(count) things in v") }
            return list
        }
        func text(_ value: Any) throws -> String {
            guard let text = value as? String else { throw WireError("a \(kind) with something that is not text where text goes") }
            return text
        }
        func count(_ value: Any) throws -> Int {
            guard let count = whole(value) else { throw WireError("a \(kind) with something that is not a whole number where one goes") }
            return count
        }
        func array(_ value: Any) throws -> Numbers? {
            if isNull(value) { return nil }
            guard let numbers = try unpack(value, payload) as? Numbers else { throw WireError("a \(kind) with something that is not an array where one goes") }
            return numbers
        }
        func refs(_ value: Any) throws -> [Ref] {
            guard let list = value as? [Any] else { throw WireError("a \(kind) whose chunks are not a list") }
            return try list.map {
                guard let ref = try unpack($0, payload) as? Ref else { throw WireError("a \(kind) lists something that is not a chunk") }
                return ref
            }
        }

        switch kind {
        case "array":
            guard let shape = try field("shape") as? [Any], let dtype = try field("dtype") as? String, let each = itemBytes[dtype] else {
                throw WireError("array number type not accepted")
            }
            let sizes = shape.map { whole($0) ?? -1 }
            guard let start = whole(try field("at")), let bytes = whole(try field("n")), start >= 0, bytes >= 0, !sizes.contains(where: { $0 < 0 }) else {
                throw WireError("array sizes must be whole numbers, zero or more")
            }
            var numbers = each
            for size in sizes {
                let (product, over) = numbers.multipliedReportingOverflow(by: size)
                if over { throw WireError("array byte count does not match its shape") }
                numbers = product
            }
            if bytes != numbers { throw WireError("array byte count does not match its shape") }
            if start > payload.count || bytes > payload.count - start { throw WireError("array lies outside the message") }
            let from = payload.startIndex + start
            return Numbers(shape: sizes, dtype: dtype, data: payload.subdata(in: from ..< from + bytes))
        case "part":
            let v = try fixed(4)
            guard let reads = truth(v[2]), let gives = truth(v[3]) else { throw WireError("a part says true or false for what it reads and gives") }
            return Part(first: try count(v[0]), last: isNull(v[1]) ? nil : try count(v[1]), readsTokens: reads, givesScores: gives)
        case "ref":
            let v = try fixed(3)
            guard let part = try unpack(try field("part"), payload) as? Part else { throw WireError("a ref without its part") }
            return Ref(weights: try text(try field("weights")), part: part, quantization: try text(v[0]), computeDtype: try text(v[1]), version: try text(v[2]))
        case "sampling":
            let v = try fixed(2)
            guard let temperature = number(v[0]), temperature.isFinite, temperature >= 0 else { throw WireError("a temperature is a finite number, 0 or more") }
            let seed: Int? = isNull(v[1]) ? nil : try count(v[1])
            if temperature > 0 && seed == nil { throw WireError("sampling with a temperature needs a seed") }
            if let seed = seed, !(0 ..< mostSeed).contains(seed) { throw WireError("a seed is a whole number from 0 to below 2**53") }
            return Sampling(temperature: temperature, seed: seed)
        case "output":
            guard let tokens = try field("tokens") as? [Any] else { throw WireError("an output's tokens are a list") }
            return Output(hidden: try array(try field("hidden")), tokens: try tokens.map(count), scores: try array(try field("scores")), read: try count(try field("read")))
        case "layer":
            guard let keys = try array(try field("k")), let values = try array(try field("v")) else { throw WireError("a layer holds two arrays") }
            return LayerKept(keys: keys, values: values)
        case "state":
            let v = try fixed(4)
            guard let listed = try field("layers") as? [Any] else { throw WireError("a state's layers are a list") }
            let layers: [(Int, LayerKept)] = try listed.map {
                guard let pair = $0 as? [Any], pair.count == 2, let kept = try unpack(pair[1], payload) as? LayerKept else { throw WireError("a state's layers are pairs of a number and a layer") }
                return (try count(pair[0]), kept)
            }
            return JobState(read: try count(try field("read")), layers: layers, weights: try text(v[0]), quantization: try text(v[1]), computeDtype: try text(v[2]), version: try text(v[3]))
        case "slot":
            let v = try fixed(4)
            guard let batch = truth(v[3]) else { throw WireError("a slot's batch setting must be true or false") }
            var room: Int? = nil  // a hint a device from before it ignores
            if !isNull(object["room"]) {
                guard let given = whole(object["room"]!), given > 0 else { throw WireError("a slot's room is a whole number of positions, more than 0") }
                room = given
            }
            return Slot(name: try text(v[0]), seats: try count(v[1]), memory: isNull(v[2]) ? nil : try count(v[2]), batch: batch,
                        chunks: try refs(try field("chunks")), writable: try refs(object["writable"] ?? [Any]()), room: room)
        case "update":
            let v = try fixed(6)
            _ = try unpack(try field("part"), payload)
            guard let arrays = try field("arrays") as? [Any] else { throw WireError("an update holds arrays") }
            for item in arrays {
                guard let pair = item as? [Any], pair.count == 2, try unpack(pair[1], payload) is Numbers else { throw WireError("an update holds arrays") }
            }
            return Update(weights: try text(v[0]))
        case "settled":
            let v = try fixed(10)
            guard let started = number(v[3]), let finished = number(v[4]) else { throw WireError("a settlement's times are numbers") }
            return Settled(chunkID: try text(v[0]), job: try text(v[1]), kind: try text(v[2]), started: started, finished: finished, outcome: try text(v[5]),
                           tokens: try count(v[6]), read: try count(v[7]), firstToken: number(v[8]), seq: try count(v[9]))
        case "map":
            guard let items = try field("items") as? [Any] else { throw WireError("a map's items are a list") }
            return Pairs(items: try items.map {
                guard let pair = $0 as? [Any], pair.count == 2 else { throw WireError("a map's items are pairs") }
                return (try unpack(pair[0], payload), try unpack(pair[1], payload))
            })
        default:
            throw WireError("unknown kind of value: \(kind)")
        }
    }

    /// One frame's message, read through ``exactly(n)``, which gives n bytes or throws.
    static func read(mostPayload: Int, head: Data, exactly: (Int) throws -> Data) throws -> Any {
        let sizes = [UInt8](head)
        guard sizes.count == 12 else { throw WireError("message is cut short") }
        let described = sizes[0 ..< 4].reduce(0) { $0 << 8 | Int($1) }
        let carried = sizes[4 ..< 12].reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        if described > mostDescription { throw WireError("message description of \(described) bytes is over the limit") }
        if carried > UInt64(mostPayload) { throw WireError("message of \(carried) bytes is over the limit of \(mostPayload)") }
        let description = try exactly(described)
        let payload = carried > 0 ? try exactly(Int(carried)) : Data()
        guard let parsed = try? JSONSerialization.jsonObject(with: description, options: [.fragmentsAllowed]) else {
            throw WireError("message description is not valid")
        }
        return try unpack(parsed, payload)
    }

    static func decode(_ frame: Data) throws -> Any {
        var at = frame.startIndex
        func take(_ count: Int) throws -> Data {
            guard count <= frame.endIndex - at else { throw WireError("message is cut short") }
            at += count
            return frame.subdata(in: at - count ..< at)
        }
        return try read(mostPayload: Int.max, head: try take(12), exactly: take)
    }

    // -- writing

    private static func pack(_ value: Any, _ blobs: inout Data) throws -> Any {
        switch value {
        case let numbers as Numbers:
            let start = blobs.count
            blobs.append(numbers.data)
            return ["$": "array", "shape": numbers.shape, "dtype": numbers.dtype, "at": start, "n": numbers.data.count] as [String: Any]
        case let part as Part:
            return ["$": "part", "v": [part.first, orNull(part.last), part.readsTokens, part.givesScores] as [Any]] as [String: Any]
        case let ref as Ref:
            return ["$": "ref", "weights": ref.weights, "part": try pack(ref.part, &blobs), "v": [ref.quantization, ref.computeDtype, ref.version]] as [String: Any]
        case let sampling as Sampling:
            return ["$": "sampling", "v": [sampling.temperature, orNull(sampling.seed)] as [Any]] as [String: Any]
        case let output as Output:
            return ["$": "output", "hidden": try output.hidden.map { try pack($0, &blobs) } ?? NSNull(), "tokens": output.tokens,
                    "scores": try output.scores.map { try pack($0, &blobs) } ?? NSNull(), "read": output.read] as [String: Any]
        case let kept as LayerKept:
            return ["$": "layer", "k": try pack(kept.keys, &blobs), "v": try pack(kept.values, &blobs)] as [String: Any]
        case let state as JobState:
            return ["$": "state", "read": state.read, "layers": try state.layers.map { [$0.0, try pack($0.1, &blobs)] as [Any] },
                    "v": [state.weights, state.quantization, state.computeDtype, state.version]] as [String: Any]
        case let slot as Slot:
            var packed: [String: Any] = ["$": "slot", "v": [slot.name, slot.seats, orNull(slot.memory), slot.batch] as [Any],
                                         "chunks": try slot.chunks.map { try pack($0, &blobs) }, "writable": try slot.writable.map { try pack($0, &blobs) }]
            if let room = slot.room { packed["room"] = room }
            return packed
        case let settled as Settled:
            return ["$": "settled", "v": [settled.chunkID, settled.job, settled.kind, settled.started, settled.finished, settled.outcome, settled.tokens,
                                          settled.read, orNull(settled.firstToken), settled.seq] as [Any]] as [String: Any]
        case let pairs as Pairs:
            if pairs.items.isEmpty { return [String: Any]() }
            return ["$": "map", "items": try pairs.items.map { [try pack($0.0, &blobs), try pack($0.1, &blobs)] as [Any] }] as [String: Any]
        case let object as [String: Any]:
            if object["$"] != nil { throw WireError("cannot send a table with a key called $") }
            return try object.mapValues { try pack($0, &blobs) }
        case let list as [Any]:
            return try list.map { try pack($0, &blobs) }
        case let number as NSNumber:
            if !isTruth(number) && CFNumberIsFloatType(number) && !number.doubleValue.isFinite { throw WireError("cannot send this: a number that is not one, or without end") }
            return number
        case is String, is NSNull:
            return value
        default:
            throw WireError("cannot send a \(type(of: value))")
        }
    }

    /// One frame holding ``message``.
    static func frame(_ message: [String: Any]) throws -> Data {
        var blobs = Data()
        let packed = try pack(message, &blobs)
        guard JSONSerialization.isValidJSONObject(packed), let description = try? JSONSerialization.data(withJSONObject: packed, options: [.withoutEscapingSlashes]) else {
            throw WireError("cannot send this")
        }
        var frame = Data(capacity: 12 + description.count + blobs.count)
        withUnsafeBytes(of: UInt32(description.count).bigEndian) { frame.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt64(blobs.count).bigEndian) { frame.append(contentsOf: $0) }
        frame.append(description)
        frame.append(blobs)
        return frame
    }

    /// Every weights name a message mentions, wherever it sits.
    static func weights(in value: Any) -> [String] {
        switch value {
        case let ref as Ref: return [ref.weights]
        case let state as JobState: return [state.weights]
        case let update as Update: return [update.weights]
        case let slot as Slot: return slot.chunks.map(\.weights)
        case let pairs as Pairs: return pairs.items.flatMap { weights(in: $0.0) + weights(in: $0.1) }
        case let object as [String: Any]: return object.values.flatMap { weights(in: $0) }
        case let list as [Any]: return list.flatMap { weights(in: $0) }
        default: return []
        }
    }
}
