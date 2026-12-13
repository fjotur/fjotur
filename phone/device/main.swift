// The device as a program on a Mac: the same code a phone runs, where it can be set against the rest of the
// pool without a phone.
//
//     FJOTUR_SECRET=... device --join HOST:PORT --name NAME --weights WEIGHTS --image FILE
//                                      [--threads ONE,SEVERAL] [--memory-gb N] [--machine NAME]
//
// It says READY once it is trying to come, notes what happens on standard error, and stops when its standard
// input closes.

import Foundation

func fail(_ why: String) -> Never {
    FileHandle.standardError.write(Data((why + "\n").utf8))
    exit(2)
}

var given: [String: String] = [:]
var words = Array(CommandLine.arguments.dropFirst())
while !words.isEmpty {
    let word = words.removeFirst()
    guard word.hasPrefix("--"), !words.isEmpty else { fail("device: \(word) is not something this takes, or it is given nothing") }
    given[String(word.dropFirst(2))] = words.removeFirst()
}
for needed in ["join", "name", "weights", "image"] where given[needed] == nil { fail("device: --\(needed) is needed") }
guard let secret = ProcessInfo.processInfo.environment["FJOTUR_SECRET"], !secret.isEmpty else {
    fail("device: FJOTUR_SECRET is not set; there is no default")
}
let point = given["join"]!.split(separator: ":")
guard point.count == 2, let port = UInt16(point[1]) else { fail("device: --join takes HOST:PORT") }
let threads = (given["threads"] ?? "2,6").split(separator: ",").compactMap { Int($0) }
guard !threads.isEmpty else { fail("device: --threads takes ONE,SEVERAL") }
let memory = Int((Double(given["memory-gb"] ?? "") ?? Double(ProcessInfo.processInfo.physicalMemory) / Double(1 << 30) * 0.75) * Double(1 << 30))

func note(_ what: String) { FileHandle.standardError.write(Data((what + "\n").utf8)) }

let engine: WholeEngine
do {
    engine = try WholeEngine(weights: given["weights"]!, image: given["image"]!, threads: (threads[0], threads.last!))
} catch let refused as Refused {
    fail("device: \(refused.message)")
}
let most = 8 << 30
let key = Link.key(of: secret)
let through = Through(host: String(point[0]), port: port, identity: given["name"]!, key: key, mostPayload: most)
let device = Device(name: given["name"]!, engine: engine, memory: memory, clock: { Date().timeIntervalSince1970 }, ask: through.ask)
let answers = Answers(device: device, allowed: [given["weights"]!], note: note)
let joined = Joined(host: String(point[0]), port: port, key: key, name: given["name"]!, machine: given["machine"], answers: answers, mostPayload: most, note: note)
joined.start()
print("READY \(joined.instance)")
fflush(stdout)
while readLine() != nil {}
joined.stop()
