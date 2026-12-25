// The device's side of the pool: it follows its rows of the assignment table (loading what they list, letting
// go of what they dropped), gives out the seats each row has, runs work on the engine it was given, and says
// what the device is doing. It decides nothing about where chunks or work should go.
//
// It does what src/fjotur/agent.py does, request for request (docs/wire.md, section 6): a caller
// cannot tell which of the two it is talking to, except by what the device says of its engine.

import Foundation

final class Work {
    let chunkID: String, job: String, ref: Ref, kind: String, started: Double
    var tokens = 0, read = 0
    var cancelled = false
    var slot = ""  // the row whose seat it holds
    var firstToken: Double?
    init(chunkID: String, job: String, ref: Ref, kind: String, started: Double, slot: String) {
        self.chunkID = chunkID; self.job = job; self.ref = ref; self.kind = kind; self.started = started; self.slot = slot
    }
}

/// The tokens of one job that is writing. It holds its seat until it ends.
final class Stream {
    private let device: Device, work: Work, source: Writing
    private var open = true
    fileprivate init(_ device: Device, _ work: Work, _ source: Writing) { self.device = device; self.work = work; self.source = source }

    private func finish(_ outcome: String) {
        if open {
            open = false
            device.end(work, outcome)
        }
    }

    /// The next token, or nil when the writing is over (done, or stopped after the token it was on).
    func next() throws -> Int? {
        if !open { return nil }
        if device.stopped(work) {
            finish("cancelled")
            return nil
        }
        do {
            guard let token = try source.next() else {
                finish("done")
                return nil
            }
            device.wrote(work)
            return token
        } catch {
            finish("failed")
            throw error
        }
    }

    /// Stop taking tokens; the seat is given back.
    func close() { finish("cancelled") }
}

final class Device {
    /// A request to another device, by its name: what it answered, or why it could not.
    typealias Ask = (_ name: String, _ op: String, _ args: [String: Any]) throws -> Any

    private struct Key: Hashable { let ref: Ref, job: String }

    let name: String
    private let engine: WholeEngine
    private let memory: Int
    private let clock: () -> Double
    private let ask: Ask
    private let keepSettled: Int

    private let gate = NSCondition()  // over everything below; told whenever work ends
    private let shown = NSLock()      // the table as it is said: answered at once, whatever else is going on
    private var said: [Slot] = []
    private var table: [Slot] = []
    private var failed: [Ref: String] = [:]         // chunks that could not be loaded, and why
    private var loaded: [(ref: Ref, bytes: Int)] = []  // in the order they were loaded
    private var jobs: [Ref: Set<String>] = [:]      // chunk -> jobs it remembers
    private var working: [String: Work] = [:]       // work holding a seat
    private var forgetting = Set<Key>()             // to forget once their work ends
    private var settled: [Settled] = []             // the latest ``keepSettled``, oldest first
    private var settledCount = 0                    // all there ever were; the next one's number
    private var stood: [Key: Int] = [:]             // where each job stood after its last pass here
    private var home: [Key: String] = [:]           // the row each job is in, per chunk

    /// ``memory``: bytes this device gives the pool. ``ask``: how another device is reached by name.
    init(name: String, engine: WholeEngine, memory: Int, clock: @escaping () -> Double, ask: @escaping Ask, keepSettled: Int = 100_000) {
        self.name = name; self.engine = engine; self.memory = memory; self.clock = clock; self.ask = ask; self.keepSettled = keepSettled
    }

    private func locked<T>(_ body: () throws -> T) rethrows -> T {
        gate.lock(); defer { gate.unlock() }
        return try body()
    }

    // -- the assignment table

    func rows() -> [Slot] {
        shown.lock(); defer { shown.unlock() }
        return said
    }

    func assign(_ slots: [Slot]) throws {
        try locked {
            try check(slots)
            let seats = try reseat(slots)
            table = slots
            shown.lock(); said = slots; shown.unlock()
            failed.removeAll()
            // A job stays in the row it started in for as long as that row holds the chunk.
            home = home.filter { entry in slots.contains { $0.name == entry.value && $0.chunks.contains(entry.key.ref) } }
            for work in working.values {
                if let seat = seats[work.chunkID] {
                    work.slot = seat
                    home[Key(ref: work.ref, job: work.job)] = seat
                }
            }
            follow()
            if !failed.isEmpty {
                throw Refused.agent(failed.map { "could not load \($0.key.weights): \($0.value)" }.sorted().joined(separator: "; "))
            }
        }
    }

    private func check(_ slots: [Slot]) throws {
        if Set(slots.map(\.name)).count != slots.count { throw Refused.agent("slot names repeat") }
        let refs = slots.flatMap(\.chunks)
        // Sharing passes is per chunk in the engine, so a row that batches cannot share a chunk with another row.
        for slot in slots where slot.batch && slot.chunks.contains(where: { ref in refs.filter { $0 == ref }.count > 1 }) {
            throw Refused.agent("slot \(slot.name) batches, so its chunks cannot be in another slot as well")
        }
        for slot in slots {
            if let most = slot.memory, try engine.bytesTogether(slot.chunks) > most { throw Refused.agent("not enough memory in slot \(slot.name)") }
        }
        let budgets = slots.reduce(0) { $0 + ($1.memory ?? 0) }
        if max(budgets, try engine.bytesTogether(refs)) > memory { throw Refused.agent("not enough memory on the device") }
    }

    private static func order(_ a: Ref, _ b: Ref) -> Bool {
        (a.weights, a.part.first, a.part.last ?? Int.max, a.part.readsTokens ? 1 : 0, a.part.givesScores ? 1 : 0, a.version)
            < (b.weights, b.part.first, b.part.last ?? Int.max, b.part.readsTokens ? 1 : 0, b.part.givesScores ? 1 : 0, b.version)
    }

    /// Chunks the table lists, in table order.
    private func wanted() -> [Ref] {
        var seen = Set<Ref>(), listed: [Ref] = []
        for slot in table {
            for ref in slot.chunks.sorted(by: Device.order) where seen.insert(ref).inserted { listed.append(ref) }
        }
        return listed
    }

    private func slots(of ref: Ref) -> [Slot] { table.filter { $0.chunks.contains(ref) } }

    private func seatsTaken(_ slot: Slot) -> Int { working.values.filter { $0.slot == slot.name && slot.chunks.contains($0.ref) }.count }

    /// Where running work sits under a new table: work -> row. Work stays in its row while that row, by name,
    /// still holds its chunk; otherwise it takes a free seat in a row that holds the chunk now. Refused if the
    /// table has no seat for work that is running; work on a chunk the table drops altogether keeps running and
    /// is not counted.
    private func reseat(_ slots: [Slot]) throws -> [String: String] {
        var left: [String: Int] = [:]
        for slot in slots { left[slot.name] = slot.seats }
        var seats: [String: String] = [:], moving: [Work] = []
        for work in working.values.sorted(by: { $0.started < $1.started }) {
            if slots.contains(where: { $0.name == work.slot && $0.chunks.contains(work.ref) }) {
                seats[work.chunkID] = work.slot
                left[work.slot, default: 0] -= 1
            } else {
                moving.append(work)
            }
        }
        for slot in slots where left[slot.name, default: 0] < 0 { throw Refused.agent("slot \(slot.name) already runs more than that") }
        for work in moving {
            let options = slots.filter { $0.chunks.contains(work.ref) }.map(\.name)
            if options.isEmpty { continue }
            guard let name = options.first(where: { left[$0, default: 0] > 0 }) else { throw Refused.agent("slot \(options[0]) already runs more than that") }
            seats[work.chunkID] = name
            left[name, default: 0] -= 1
        }
        return seats
    }

    private func holds(_ ref: Ref) -> Bool { loaded.contains { $0.ref == ref } }

    private func follow() {
        let wanted = self.wanted()
        for ref in loaded.map(\.ref) where !wanted.contains(ref) {
            if working.values.contains(where: { $0.ref == ref }) { continue }  // it leaves when its last work does
            try? engine.unload(ref)
            stood = stood.filter { $0.key.ref != ref }
            loaded.removeAll { $0.ref == ref }
            jobs[ref] = nil
        }
        for ref in wanted where !holds(ref) && failed[ref] == nil {
            // What matters is what this chunk and everything in memory take together.
            guard let together = try? engine.bytesTogether(loaded.map(\.ref) + [ref]), together <= memory else { break }
            do {
                loaded.append((ref, try engine.load(ref)))
            } catch let refused as Refused {
                failed[ref] = refused.message
            } catch {
                failed[ref] = "\(error)"
            }
        }
    }

    func sizeOf(_ refs: [Ref]) throws -> Int { try engine.bytesTogether(refs) }

    func numerics(_ ref: Ref) throws -> [String] { try engine.numerics(ref) }

    // -- work

    /// The rows this chunk is in, or the reason it cannot be used.
    @discardableResult
    private func usable(_ ref: Ref) throws -> [Slot] {
        let slots = self.slots(of: ref)
        if let why = failed[ref] { throw Refused.agent("chunk could not be loaded: \(why)") }
        if !holds(ref) { throw Refused.agent(slots.isEmpty ? "chunk is not loaded here" : "chunk is still waiting for memory") }
        if slots.isEmpty { throw Refused.agent("chunk is being unloaded") }
        return slots
    }

    /// The row whose seat the job's next work takes: the row the job is in if that has a seat, else any with one.
    /// A job with work still running on the chunk does not change row.
    private func seat(for ref: Ref, _ job: String) throws -> Slot {
        let slots = try usable(ref)
        let at = home[Key(ref: ref, job: job)]
        let running = working.values.contains { $0.ref == ref && $0.job == job }
        let ordered = slots.filter { $0.name == at } + slots.filter { $0.name != at }
        for slot in running && at != nil ? Array(ordered.prefix(1)) : ordered where seatsTaken(slot) < slot.seats { return slot }
        throw Refused.agent("slot \(ordered[0].name) has no free seat")
    }

    private func begin(_ chunkID: String, _ ref: Ref, _ job: String, _ kind: String) throws -> Work {
        try locked {
            try usable(ref)
            if working[chunkID] != nil { throw Refused.agent("work chunk \(chunkID) is already running here") }
            let slot = try seat(for: ref, job)
            if forgetting.contains(Key(ref: ref, job: job)) { throw Refused.agent("job \(job) is being forgotten here") }
            let work = Work(chunkID: chunkID, job: job, ref: ref, kind: kind, started: clock(), slot: slot.name)
            home[Key(ref: ref, job: job)] = slot.name
            working[chunkID] = work
            jobs[ref, default: []].insert(job)
            return work
        }
    }

    fileprivate func end(_ work: Work, _ outcome: String) {
        let key = Key(ref: work.ref, job: work.job)
        let forget: Bool = locked {
            working[work.chunkID] = nil
            settled.append(Settled(chunkID: work.chunkID, job: work.job, kind: work.kind, started: work.started, finished: clock(), outcome: outcome,
                                   tokens: work.tokens, read: work.read, firstToken: work.firstToken, seq: settledCount))
            settledCount += 1
            if settled.count > keepSettled { settled.removeFirst(settled.count - keepSettled) }
            let forget = forgetting.contains(key) && !working.values.contains { $0.ref == key.ref && $0.job == key.job }
            gate.broadcast()
            if forget {
                forgetting.remove(key)
                jobs[work.ref]?.remove(work.job)
                stood[key] = nil
                home[key] = nil
            }
            follow()
            return forget
        }
        if forget { try? engine.drop(work.ref, work.job) }
    }

    fileprivate func stopped(_ work: Work) -> Bool { locked { work.cancelled } }

    fileprivate func wrote(_ work: Work) {
        locked {
            if work.firstToken == nil { work.firstToken = clock() }
            work.tokens += 1
        }
    }

    /// One pass through a chunk: reading a prompt, computing some layers, or checking guesses. With ``then``,
    /// the hidden state this chunk gives is handed straight to the next device's chunk, and so on down the list;
    /// only the last one's answer comes back. With ``at``, the pass is refused unless the chunk has read exactly
    /// that many tokens of the job once ``rewind`` is taken back.
    func run(_ chunkID: String, _ ref: Ref, _ job: String, tokens: [Int]? = nil, hidden: Numbers? = nil, rewind: Int = 0, last: Int = 1,
             sampling: Sampling = Sampling(), withScores: Bool = false, then: [(String, Ref)] = [], at: Int? = nil) throws -> Output {
        let key = Key(ref: ref, job: job)
        var known: Int? = try locked {
            try usable(ref)  // say why here, before the engine is asked about a chunk it may not hold
            return stood.removeValue(forKey: key)
        }
        if at != nil || known == nil { known = try engine.tokensRead(ref, job) }  // a position to be checked is always the engine's own
        let stands = known! - rewind
        if let at = at, stands != at { throw Refused.agent("out of step on \(job): expected position \(at), this chunk is at \(stands)") }
        let work = try begin(chunkID, ref, job, "run")
        let out: Output
        do {
            out = try engine.run(ref, job, tokens: tokens, hidden: hidden, rewind: rewind, last: last, sampling: sampling, withScores: withScores)
        } catch {
            end(work, "failed")
            throw error
        }
        let cancelled: Bool = locked {
            work.tokens = out.tokens.count
            work.read = out.read - stands
            stood[key] = out.read
            return work.cancelled
        }
        end(work, cancelled ? "cancelled" : "done")
        if then.isEmpty { return out }
        if cancelled { throw Refused.agent("work chunk \(chunkID) was cancelled; its result is not handed on") }
        guard let handed = out.hidden else { throw Refused.agent("nothing to hand on: this chunk gives scores, not a hidden state") }
        let answer = try ask(then[0].0, "run", [
            "chunk_id": chunkID + ">", "ref": then[0].1, "job": job, "tokens": NSNull(), "hidden": handed, "rewind": rewind, "last": last,
            "sampling": sampling, "with_scores": withScores, "then": then.dropFirst().map { [$0.0, $0.1] as [Any] }, "at": Wire.orNull(at),
        ])
        guard let given = answer as? Output else { throw Refused.transport("\(then[0].0) answered a pass with something that is not its result") }
        return given
    }

    /// Read ``tokens`` and write up to ``most`` more, ending early after a token in ``stop``. With ``at``, the
    /// job is first set right: whatever work it has running on this chunk is stopped and waited for, and the job
    /// is taken back to having read ``at`` tokens, from where it reads ``tokens``.
    func generate(_ chunkID: String, _ ref: Ref, _ job: String, tokens: [Int], most: Int, sampling: Sampling = Sampling(), stop: Set<Int> = [],
                  at: Int? = nil, wait: Double = 30) throws -> Stream {
        if let at = at {
            self.stop(job, ref)
            if !idle(job, ref, wait) { throw Refused.agent("work of \(job) on \(name) did not stop in time") }
            let stands = try tokensRead(ref, job)
            if stands < at { throw Refused.agent("\(job) has read \(stands) tokens here, not the \(at) it is to go on from") }
            if stands > at { try self.rewind(ref, job, stands - at) }
        }
        let work = try begin(chunkID, ref, job, "generate")
        locked {
            stood[Key(ref: ref, job: job)] = nil
            work.read = tokens.count
        }
        return Stream(self, work, Writing(engine, ref, job, tokens: tokens, most: most, sampling: sampling, stop: stop))
    }

    /// Stop work after the token it is on. Stopping work that has ended, or was never here, is not an error.
    func cancel(_ chunkID: String) { locked { working[chunkID]?.cancelled = true } }

    /// Stop a job's work here after the token it is on, and go on remembering the job.
    func stop(_ job: String, _ ref: Ref?) {
        locked {
            for work in working.values where work.job == job && (ref == nil || ref == work.ref) { work.cancelled = true }
        }
    }

    // -- what chunks remember of jobs

    func tokensRead(_ ref: Ref, _ job: String) throws -> Int {
        try locked {
            try usable(ref)
            stood[Key(ref: ref, job: job)] = nil
        }
        return try engine.tokensRead(ref, job)
    }

    func rewind(_ ref: Ref, _ job: String, _ tokens: Int) throws {
        try locked {
            try usable(ref)
            stood[Key(ref: ref, job: job)] = nil
        }
        try engine.rewind(ref, job, tokens)
    }

    func exportState(_ ref: Ref, _ job: String) throws -> JobState {
        try locked { if !holds(ref) { throw Refused.agent("chunk is not loaded here") } }
        return try engine.exportState(ref, job)
    }

    func importState(_ ref: Ref, _ job: String, _ state: JobState) throws {
        try locked {
            try usable(ref)
            jobs[ref, default: []].insert(job)
            stood[Key(ref: ref, job: job)] = nil
        }
        try engine.importState(ref, job, state)
    }

    /// Hand what a chunk here remembers of a job straight to a chunk on another device (or to this one, under
    /// another job's name). Gives the bytes handed over. This device still remembers the job afterwards.
    func giveState(_ ref: Ref, _ job: String, to: (String, Ref), asJob: String?) throws -> Int {
        let state = try exportState(ref, job)
        if to.0 == name {
            try importState(to.1, asJob ?? job, state)
        } else {
            _ = try ask(to.0, "import_state", ["ref": to.1, "job": asJob ?? job, "state": state])
        }
        return state.bytes
    }

    /// Forget a job on every chunk here, or on one of them. A job with work still running here is refused,
    /// unless ``stop``: then that work is stopped and the job is forgotten as soon as it ends.
    func drop(_ job: String, _ ref: Ref?, stop: Bool) throws {
        let now: [Ref] = try locked {
            let running = working.values.filter { $0.job == job && (ref == nil || ref == $0.ref) }
            if !running.isEmpty && !stop { throw Refused.agent("job \(job) still has work running here") }
            for work in running { work.cancelled = true }
            let busy = Set(running.map(\.ref))
            let holders = jobs.filter { $0.value.contains(job) && (ref == nil || ref == $0.key) }.map(\.key)
            for held in holders where busy.contains(held) { forgetting.insert(Key(ref: held, job: job)) }
            let now = holders.filter { !busy.contains($0) }
            for held in now {
                jobs[held]?.remove(job)
                stood[Key(ref: held, job: job)] = nil
                home[Key(ref: held, job: job)] = nil
            }
            return now
        }
        for held in now { try engine.drop(held, job) }
    }

    /// Wait until no work of this job is running here, and say whether that came true in time.
    func idle(_ job: String, _ ref: Ref?, _ wait: Double) -> Bool {
        let until = Date().addingTimeInterval(max(wait, 0))
        return locked {
            func busy() -> Bool { working.values.contains { $0.job == job && (ref == nil || ref == $0.ref) } }
            while busy() { if !gate.wait(until: until) { break } }
            return !busy()
        }
    }

    func settledSince(_ seq: Int, _ limit: Int) -> [String: Any] {
        locked {
            let oldest = settledCount - settled.count
            let kept = Array(settled.filter { $0.seq >= seq }.prefix(max(1, limit)))
            let following = kept.last.map { $0.seq + 1 } ?? max(seq, settledCount)
            return ["records": kept, "next": following, "total": settledCount, "missed": max(0, oldest - seq)]
        }
    }

    // -- saying what the device is doing

    func live() -> [String: Any] {
        locked {
            let wanted = self.wanted()
            let remembered: [(Any, Any)] = jobs.filter { holds($0.key) }.map { entry in
                var each: [String: Any] = [:]
                for job in entry.value { each[job] = (try? engine.jobBytes(entry.key, job)) ?? 0 }
                return (entry.key, each)
            }
            return [
                "device": name,
                "loaded": Pairs(items: loaded.map { ($0.ref, $0.bytes) }),
                "draining": loaded.map(\.ref).filter { !wanted.contains($0) },
                "waiting_for_memory": wanted.filter { !holds($0) && failed[$0] == nil },
                "failed_to_load": Pairs(items: failed.map { ($0.key, $0.value) }),
                "owner": ["checked": false],
                "running": working.values.sorted { $0.started < $1.started }.map {
                    ["chunk_id": $0.chunkID, "job": $0.job, "chunk": $0.ref, "kind": $0.kind, "tokens_so_far": $0.tokens] as [String: Any]
                },
                "free_memory_bytes": memory - engine.usedBytes(),
                // the phone's memory is shared with everything on it: what its owner lends is the measure
                "device_room_bytes": NSNull(),
                "device_room_by_context": NSNull(),  // (as the line above: nothing is said of the phone's memory by length of text)
                "job_memory_bytes": Pairs(items: remembered),  // not counted against any row's budget
                "measured_at": clock(),
            ]
        }
    }

    // -- timing itself

    /// Time this device on its model the way measure.py does: a one-token pass through one layer and through
    /// several, taking turns, the fastest of each kept, and the difference divided by the extra layers. The
    /// probe chunks are added to the table for the duration and removed afterwards.
    func timeLayers(weights: String, totalLayers: Int, layers: Int?, repeats: Int = 8, warmup: Int = 2) throws -> [String: Any] {
        let deep = layers ?? max(2, totalLayers / 2)
        if deep < 2 { throw Refused.agent("the deeper probe goes through at least two layers") }
        let one = Ref(weights: weights, part: Part(first: 0, last: 1, readsTokens: true, givesScores: false))
        let many = Ref(weights: weights, part: Part(first: 0, last: deep, readsTokens: true, givesScores: false))
        let scorer = Ref(weights: weights, part: Part(first: totalLayers, last: nil, readsTokens: false, givesScores: true))
        let before = locked { table }
        let names = Set(before.map(\.name))
        let slot = (0 ... names.count).map { "measure-\($0)" }.first { !names.contains($0) }!
        let job = "measure"
        var counter = 0
        func timed(_ chunk: Ref, tokens: [Int]? = nil, hidden: Numbers? = nil) throws -> (Double, Output) {
            counter += 1
            let began = DispatchTime.now().uptimeNanoseconds
            let out = try run("\(job)-\(counter)", chunk, job, tokens: tokens, hidden: hidden)
            return (Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6, out)
        }
        var samples: [String: [Double]] = ["one_layer": [], "many_layers": [], "score": []]
        var hiddenBytes = 0, stateBytes = 0
        do {
            try assign(before + [Slot(name: slot, seats: 1, memory: nil, batch: false, chunks: [one, many, scorer], writable: [])])
            // Ordinary tokens, from the thousandth on; of a model that has not that many (a small one made to try something on), its first ones.
            let (first, some) = engine.vocab >= 2000 ? (1000, 1000) : (0, max(engine.vocab, 1))
            let prompt = (0 ..< 16).map { first + $0 % some }
            _ = try timed(one, tokens: prompt)
            _ = try timed(many, tokens: prompt)
            for round in 0 ..< warmup + repeats {
                let (a, out) = try timed(one, tokens: [first])
                let (b, _) = try timed(many, tokens: [first])
                let (c, _) = try timed(scorer, hidden: out.hidden)
                hiddenBytes = out.hidden?.data.count ?? 0
                if round >= warmup {
                    samples["one_layer"]!.append(a); samples["many_layers"]!.append(b); samples["score"]!.append(c)
                }
            }
            let state = try exportState(many, job)
            stateBytes = state.bytes / max(state.read * deep, 1)
        } catch {
            try? assign(before)
            throw error
        }
        try assign(before)  // also forgets the probe job, whose chunks leave with the row
        let fastestOne = samples["one_layer"]!.min() ?? 0, fastestMany = samples["many_layers"]!.min() ?? 0
        let perLayer = max(fastestMany - fastestOne, 0) / Double(deep - 1)
        let perPass = max(fastestOne - perLayer, 0)
        return ["ms_per_layer": perLayer, "ms_per_pass": perPass,
                // The scoring probe is itself a pass (of no layers), so take that part out.
                "ms_to_score": max((samples["score"]!.min() ?? 0) - perPass, 0),
                "state_bytes": stateBytes, "hidden_bytes": hiddenBytes, "samples": samples,
                "positions": engine.positions]  // the model file's table: a job here can fill no more
    }
}
