// The whole-number model as an engine of the pool, on a device that has no Python: the pool's side of things
// (which chunks are loaded, whose jobs, what crosses to other devices and in which form) over the processor
// core's C code and a model's file laid out beforehand. It computes what engines/whole/engine.py computes over
// the same core, to the bit, and says so in ``numerics`` by saying which file of whole numbers the model was
// laid out from.
//
// What it does not do, and says so when asked: choose a token by chance, and train.

import Foundation

/// What a request is answered with when it cannot be done: the kind is what goes over the wire.
struct Refused: Error {
    let kind: String
    let message: String

    static func agent(_ message: String) -> Refused { Refused(kind: "AgentError", message: message) }
    static func engine(_ message: String) -> Refused { Refused(kind: "EngineError", message: message) }
    static func notImplemented(_ message: String) -> Refused { Refused(kind: "NotImplementedError", message: message) }
    static func transport(_ message: String) -> Refused { Refused(kind: "TransportError", message: message) }
}

final class WholeEngine {
    static let scoresAfterThePoint = 12  // a score is a whole number of 2^-12ths
    static let table = -1, scores = -2   // the pieces that are not a layer

    let weights: String
    let holds: String
    let layers: Int, width: Int, vocab: Int, positions: Int, kvHeads: Int, head: Int
    let tied: Bool

    private let image: UnsafeMutableRawPointer
    private let model: UnsafeRawPointer
    private let room: Int
    private let one = NSLock()   // one call computes at a time
    private let book = NSLock()  // over which chunks and jobs there are, for whoever only asks how much they take:
                                 // whoever changes them holds both, so asking does not wait for a pass to end
    private var chunks: [Ref: Chunk] = [:]
    private var users: [Int: Int] = [:]  // piece -> how many loaded chunks need it

    private final class Job {
        let state: UnsafeMutableRawPointer
        let layers: Int, room: Int, each: Int
        init?(model: UnsafeRawPointer, layers: Int, room: Int, each: Int) {
            guard let state = state_of(model, Int64(layers), Int64(room)) else { return nil }
            self.state = state; self.layers = layers; self.room = room; self.each = each
        }
        deinit { state_free(state) }
        var read: Int { Int(state_read(state)) }
        var bytes: Int { 2 * layers * room * each * MemoryLayout<Int16>.size }
    }

    private final class Chunk {
        let pieces: [Int]
        let first: Int, last: Int
        let readsTokens: Bool, givesScores: Bool
        var jobs: [String: Job] = [:]
        init(pieces: [Int], first: Int, last: Int, readsTokens: Bool, givesScores: Bool) {
            self.pieces = pieces; self.first = first; self.last = last; self.readsTokens = readsTokens; self.givesScores = givesScores
        }
    }

    /// ``weights``: the name the model goes by. ``path``: its file, laid out for this processor. ``room``: tokens
    /// a job can read at most (never more than the model has positions for).
    init(weights: String, image path: String, threads: (one: Int, several: Int), room: Int = 2048) throws {
        var why = [CChar](repeating: 0, count: 200)
        guard let image = image_open(path, Int32(threads.one), Int32(threads.several), &why, why.count) else {
            throw Refused.engine("\(weights): the model could not be opened: \(String(cString: why))")
        }
        let model = image_model(image)!
        let holds = String(cString: image_holds(image))
        if holds.isEmpty {
            image_close(image)
            throw Refused.engine("\(weights): its file does not say which file of whole numbers it was laid out from, so this device cannot say which model it computes")
        }
        if model_layers_alike(model) == 0 {  // (what a job remembers is made, sized and handed over here by the first layer's sizes)
            image_close(image)
            throw Refused.engine("\(weights): its layers have sizes of their own, and this device holds models whose layers are all of one size")
        }
        self.weights = weights; self.image = image; self.model = model; self.holds = holds; self.room = room
        layers = Int(model_layers(model)); width = Int(model_width(model)); vocab = Int(model_vocab(model)); positions = Int(model_positions(model))
        kvHeads = Int(model_kv_heads(model)); head = Int(model_head(model)); tied = image_tied(image) != 0
        for piece in [WholeEngine.table, WholeEngine.scores] + Array(0 ..< layers) where image_bytes(image, Int64(piece)) < 0 {
            image_close(image)
            throw Refused.engine("\(weights): its file does not have the model's pieces where this device looks for them")
        }
    }

    deinit {
        chunks.removeAll()
        image_close(image)
    }

    // -- which model

    private func named(_ ref: Ref) throws {
        if !ref.quantization.isEmpty || !ref.computeDtype.isEmpty {
            throw Refused.engine("\(ref.weights): this engine computes one thing from a model's file of whole numbers; it was asked for '\(ref.quantization.isEmpty ? ref.computeDtype : ref.quantization)'")
        }
        if ref.version != "base" { throw Refused.engine("\(ref.weights): version \(ref.version) is not held here; this engine does not train") }
        if ref.weights != weights { throw Refused.engine("\(ref.weights): no file of whole numbers for it here") }
    }

    /// The pieces a chunk needs in memory.
    private func pieces(_ ref: Ref) throws -> [Int] {
        let part = ref.part, last = part.last ?? layers
        guard 0 <= part.first, part.first <= last, last <= layers else {
            throw Refused.engine("\(ref.weights) has \(layers) layers; cannot hold \(part.first) to \(last)")
        }
        if part.readsTokens && part.first != 0 { throw Refused.engine("a chunk that reads tokens must start at the first layer") }
        if part.givesScores && last != layers { throw Refused.engine("a chunk that gives scores must end at the last layer") }
        var needed = Array(part.first ..< last)
        if part.readsTokens || (part.givesScores && tied) { needed.append(WholeEngine.table) }
        if part.givesScores { needed.append(WholeEngine.scores) }
        return needed
    }

    private func bytes(_ piece: Int) -> Int { Int(image_bytes(image, Int64(piece))) }

    func numerics(_ ref: Ref) throws -> [String] {
        try named(ref)
        return ["whole numbers", "\(holds); arithmetic \(arithmetic())"]  // (as the engine of the pool says it: engines/whole/engine.py)
    }

    // -- memory

    func load(_ ref: Ref) throws -> Int {
        one.lock(); defer { one.unlock() }
        if chunks[ref] != nil { throw Refused.engine("chunk is already loaded: \(ref)") }
        try named(ref)
        let needed = try pieces(ref)
        var added = 0
        book.lock(); defer { book.unlock() }
        for piece in needed {
            if users[piece, default: 0] == 0 { added += bytes(piece) }
            users[piece, default: 0] += 1
        }
        let last = ref.part.last ?? layers
        let holdsLayers = needed.contains { $0 >= 0 }
        chunks[ref] = Chunk(pieces: needed, first: holdsLayers ? ref.part.first : last, last: last, readsTokens: ref.part.readsTokens, givesScores: ref.part.givesScores)
        return added
    }

    func unload(_ ref: Ref) throws {
        one.lock(); defer { one.unlock() }
        let chunk = try loaded(ref)
        book.lock(); defer { book.unlock() }
        chunks[ref] = nil
        for piece in chunk.pieces {
            users[piece, default: 1] -= 1
            if users[piece] == 0 { users[piece] = nil }
        }
    }

    func usedBytes() -> Int {
        book.lock(); defer { book.unlock() }
        return users.keys.reduce(0) { $0 + bytes($1) }
    }

    func bytesTogether(_ refs: [Ref]) throws -> Int {
        one.lock(); defer { one.unlock() }
        var wanted = Set<Int>()
        for ref in refs {
            try named(ref)
            wanted.formUnion(try pieces(ref))
        }
        return wanted.reduce(0) { $0 + bytes($1) }
    }

    private func loaded(_ ref: Ref) throws -> Chunk {
        guard let chunk = chunks[ref] else { throw Refused.engine("chunk is not loaded: \(ref)") }
        return chunk
    }

    // -- one pass

    private func memory(_ chunk: Chunk, _ job: String) throws -> Job {
        if let kept = chunk.jobs[job] { return kept }
        guard let made = Job(model: model, layers: max(chunk.last - chunk.first, 1), room: min(room, positions), each: kvHeads * head) else {
            throw Refused.engine("\(job): no memory left on this device to remember another job")
        }
        book.lock(); chunk.jobs[job] = made; book.unlock()
        return made
    }

    private func takeBack(_ chunk: Chunk, _ job: String, _ count: Int) throws -> Job {
        let memory = try self.memory(chunk, job)
        if count > memory.read { throw Refused.engine("cannot take back \(count) tokens of \(job): only \(memory.read) were read") }
        state_stands_at(memory.state, Int64(max(memory.read - count, 0)))
        return memory
    }

    func run(_ ref: Ref, _ job: String, tokens: [Int]? = nil, hidden: Numbers? = nil, rewind: Int = 0, last: Int = 1,
             sampling: Sampling = Sampling(), withScores: Bool = false) throws -> Output {
        one.lock(); defer { one.unlock() }
        let chunk = try loaded(ref)
        for token in tokens ?? [] where !(0 ..< vocab).contains(token) {  // (said as every engine says it, engine.tokens_fit, before anything of the job is touched)
            throw Refused.engine("not a token of this model: '\(token)' (its tokens are 0 to \(vocab - 1))")
        }
        if (tokens == nil) == (hidden == nil) { throw Refused.engine("pass either tokens or a hidden state") }
        if (tokens != nil) != chunk.readsTokens { throw Refused.engine("this chunk reads " + (chunk.readsTokens ? "tokens" : "a hidden state")) }
        // Anything but 0 is a temperature to draw at (Chance); one that is no temperature is refused there, not taken for 0.
        let byChance = chunk.givesScores && sampling.temperature != 0
        let temperature = byChance ? try Chance.temperature(of: sampling.temperature) : 0
        guard !byChance || sampling.seed != nil else { throw Refused.engine("sampling with a temperature needs a seed") }
        var stream: [Int32]? = nil
        if let hidden = hidden {
            guard hidden.dtype == "int32", hidden.shape.count == 3, hidden.shape[0] == 1, hidden.shape[2] == width else {
                throw Refused.engine("got a hidden state of shape \(hidden.shape) in \(hidden.dtype); this engine's is (1, positions, \(width)) in int32")
            }
            stream = [Int32](repeating: 0, count: hidden.shape[1] * width)
            _ = stream!.withUnsafeMutableBytes { hidden.data.copyBytes(to: $0) }
        }
        let length = tokens?.count ?? hidden!.shape[1]
        if length < 1 { throw Refused.engine("a pass needs at least one position") }
        if chunk.givesScores && !(1 ... length).contains(last) { throw Refused.engine("asked for the last \(last) positions of a pass over \(length)") }
        let memory = try takeBack(chunk, job, rewind)
        let wanted = chunk.givesScores ? last : 1
        var best = [Int64](repeating: 0, count: max(wanted, 1))
        var rows = [Int32](repeating: 0, count: chunk.givesScores && (withScores || byChance) ? wanted * vocab : 0)
        var out = [Int32](repeating: 0, count: chunk.givesScores ? 0 : length * width)
        let given = tokens?.map { Int64(truncatingIfNeeded: $0) }
        let failed = rows.withUnsafeMutableBufferPointer { rows in
            out.withUnsafeMutableBufferPointer { out in
                read_part(model, memory.state, Int64(chunk.first), Int64(chunk.last), given, stream, Int64(length),
                          Int64(chunk.givesScores ? length - wanted : length), rows.isEmpty ? nil : rows.baseAddress, &best, nil, out.isEmpty ? nil : out.baseAddress)
            }
        }
        if failed != 0 {
            state_stands_at(memory.state, Int64(memory.read + rewind))  // nothing was read: what was taken back is still there
            throw Refused.engine("\(job): no room left for these positions, or what was given is not what this part of the model reads (it has read \(memory.read) of the \(memory.room) it has room for)")
        }
        if !chunk.givesScores {
            return Output(hidden: Numbers(shape: [1, length, width], dtype: "int32", data: out.withUnsafeBytes { Data($0) }), tokens: [], scores: nil, read: memory.read)
        }
        // A model that bends its scores before it gives them out: a token is drawn from the bent ones, and those are
        // the scores given. (The best token was said of the scores before, which is the reference's rule: bending
        // puts no score above one it was under, and of scores it makes equal the better before stands first.)
        if !rows.isEmpty { rows.withUnsafeMutableBufferPointer { bent(model, $0.baseAddress, Int64($0.count)) } }
        if byChance {  // each position's token by the number drawn for that position: the same in any pass that reads it
            let seed = UInt64(sampling.seed!), vocab = self.vocab, first = memory.read - wanted
            try rows.withUnsafeBufferPointer { rows in
                for at in 0 ..< wanted {
                    best[at] = Int64(try Chance.chosen(UnsafeBufferPointer(rebasing: rows[at * vocab ..< (at + 1) * vocab]), temperature: temperature, seed: seed,
                                                       position: UInt64(first + at)))
                }
            }
        }
        var given32: Numbers? = nil
        if withScores {  // a score is within 2^23 and a whole number of 2^-12ths: 32-bit floating point holds it exactly
            let scale = Float(1 << WholeEngine.scoresAfterThePoint)
            let floats = rows.map { Float($0) / scale }
            given32 = Numbers(shape: [last, vocab], dtype: "float32", data: floats.withUnsafeBytes { Data($0) })
        }
        return Output(hidden: nil, tokens: best.prefix(wanted).map { Int($0) }, scores: given32, read: memory.read)
    }

    // -- what a chunk remembers

    func rewind(_ ref: Ref, _ job: String, _ tokens: Int) throws {
        one.lock(); defer { one.unlock() }
        _ = try takeBack(try loaded(ref), job, tokens)
    }

    func tokensRead(_ ref: Ref, _ job: String) throws -> Int {
        one.lock(); defer { one.unlock() }
        return try loaded(ref).jobs[job]?.read ?? 0
    }

    func exportState(_ ref: Ref, _ job: String) throws -> JobState {
        one.lock(); defer { one.unlock() }
        let chunk = try loaded(ref)
        guard let memory = chunk.jobs[job] else { throw Refused.engine("nothing remembered for \(job)") }
        let read = memory.read, shape = [1, read, kvHeads, head], count = read * memory.each * MemoryLayout<Int16>.size
        var kept: [(Int, LayerKept)] = []
        for number in chunk.first ..< chunk.last {
            let at = Int64(number - chunk.first)
            kept.append((number, LayerKept(keys: Numbers(shape: shape, dtype: "int16", data: Data(bytes: state_keys(memory.state, model, at), count: count)),
                                           values: Numbers(shape: shape, dtype: "int16", data: Data(bytes: state_values(memory.state, model, at), count: count)))))
        }
        return JobState(read: read, layers: kept, weights: ref.weights, quantization: ref.quantization, computeDtype: ref.computeDtype, version: ref.version)
    }

    func importState(_ ref: Ref, _ job: String, _ state: JobState) throws {
        one.lock(); defer { one.unlock() }
        let chunk = try loaded(ref)
        guard state.weights == ref.weights, state.quantization == ref.quantization, state.computeDtype == ref.computeDtype, state.version == ref.version else {
            throw Refused.engine("state for \(job) comes from a different model chunk")
        }
        let numbers = Array(chunk.first ..< chunk.last)
        var given: [Int: LayerKept] = [:]
        for (number, kept) in state.layers { given[number] = kept }
        let missing = numbers.filter { given[$0] == nil }
        if !missing.isEmpty { throw Refused.engine("state for \(job) lacks layers \(missing)") }
        let shape = [1, state.read, kvHeads, head]
        for number in numbers {
            for array in [given[number]!.keys, given[number]!.values] where array.dtype != "int16" || array.shape != shape {
                throw Refused.engine("state for \(job), layer \(number): \(array.shape) in \(array.dtype), where this engine remembers \(shape) in int16")
            }
        }
        book.lock(); chunk.jobs[job] = nil; book.unlock()
        let memory = try self.memory(chunk, job)
        if state.read > memory.room {
            book.lock(); chunk.jobs[job] = nil; book.unlock()
            throw Refused.engine("state for \(job) holds \(state.read) tokens; there is room for \(memory.room)")
        }
        for number in numbers {
            let at = Int64(number - chunk.first), kept = given[number]!
            kept.keys.data.withUnsafeBytes { UnsafeMutableRawPointer(state_keys(memory.state, model, at))!.copyMemory(from: $0.baseAddress ?? UnsafeRawPointer(memory.state), byteCount: $0.count) }
            kept.values.data.withUnsafeBytes { UnsafeMutableRawPointer(state_values(memory.state, model, at))!.copyMemory(from: $0.baseAddress ?? UnsafeRawPointer(memory.state), byteCount: $0.count) }
        }
        state_stands_at(memory.state, Int64(state.read))
    }

    func drop(_ ref: Ref, _ job: String) throws {
        one.lock(); defer { one.unlock() }
        let chunk = try loaded(ref)
        book.lock(); chunk.jobs[job] = nil; book.unlock()
    }

    func jobBytes(_ ref: Ref, _ job: String) throws -> Int {
        book.lock(); defer { book.unlock() }
        return try loaded(ref).jobs[job]?.bytes ?? 0
    }
}

/// A job writing: read the tokens, then write one token at a time, each read back before the next. The token
/// written last has not been read back yet: whoever continues the job elsewhere passes it on.
final class Writing {
    private let engine: WholeEngine
    private let ref: Ref, job: String, sampling: Sampling, stop: Set<Int>, most: Int
    private var tokens: [Int]
    private var written = 0
    private var last = 0

    init(_ engine: WholeEngine, _ ref: Ref, _ job: String, tokens: [Int], most: Int, sampling: Sampling, stop: Set<Int>) {
        self.engine = engine; self.ref = ref; self.job = job; self.tokens = tokens; self.most = most; self.sampling = sampling; self.stop = stop
    }

    /// The next token, or nil when it has written all it was to.
    func next() throws -> Int? {
        if written >= most || (written > 0 && stop.contains(last)) { return nil }
        last = try engine.run(ref, job, tokens: written == 0 ? tokens : [last], sampling: sampling).tokens[0]
        written += 1
        return last
    }
}
