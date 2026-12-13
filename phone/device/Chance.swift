// Choosing a token by chance from whole-number scores, the same on every device: what the reference says
// (reference/integer_spec.py, "choosing a token by chance"), written here over again, in whole numbers alone.
//
// The number drawn for a position is Philox4x32 of ten rounds, keyed by the seed, counting the position. A
// token's weight is exp of how far its score is under the best, over the temperature, from a table; the weights
// are added up in the order of the tokens' numbers, and the token drawn is the first whose running total is
// above the drawn number's share of the total.

import CryptoKit
import Foundation

enum Chance {
    static let logit = 12  // scores are whole numbers of 2^-12
    static let temperatureBits = 10  // a temperature is taken to 2^-10
    static let hottest = 1 << 20  // the most a temperature is taken as
    static let weightBits = 40  // a weight to 2^-40 of the best token's

    /// The 64-bit number drawn for `position` (the place in the text whose scores are drawn from, from 0) under
    /// `seed`: the first two words of Philox4x32-10 with the seed as key and the position as counter.
    static func drawn(seed: UInt64, position: UInt64) -> UInt64 {
        let m: (UInt32, UInt32) = (0xD251_1F53, 0xCD9E_8D57), w: (UInt32, UInt32) = (0x9E37_79B9, 0xBB67_AE85)
        var c: [UInt32] = [UInt32(truncatingIfNeeded: position), UInt32(truncatingIfNeeded: position >> 32), 0, 0]
        var k: (UInt32, UInt32) = (UInt32(truncatingIfNeeded: seed), UInt32(truncatingIfNeeded: seed >> 32))
        for round in 0 ..< 10 {
            if round > 0 { k = (k.0 &+ w.0, k.1 &+ w.1) }
            let first = m.0.multipliedFullWidth(by: c[0]), second = m.1.multipliedFullWidth(by: c[2])
            c = [second.high ^ c[1] ^ k.0, second.low, first.high ^ c[3] ^ k.1, first.low]
        }
        return UInt64(c[0]) << 32 | UInt64(c[1])
    }

    /// exp(-2^-12) in units of 2^-200, its fraction dropped (the reference makes it of the series, in exact
    /// fractions): four 64-bit words, the least first.
    private static let step: [UInt64] = [0xCB03_0FDE_4780_C8BA, 0xDE38_E2BE_2D82_D549, 0xF000_7FFD_555F_FFDD, 0xFF]
    /// The first sixteen digits of the SHA-256 of the reference's table, each weight as eight bytes, the least first.
    private static let tableIs = "add6c34154d57e00"

    /// exp(-x / 2^12) to 2^-40 for x = 0, 1, ... while it is not nothing: the powers of `step` by multiplying and
    /// dropping what is past 200 bits, each rounded halves upward. nil where what comes of that is not the
    /// reference's table (then nothing is drawn here: a device does not draw by a table of its own).
    static let weights: [UInt64]? = {
        var power: [UInt64] = [0, 0, 0, 1 << 8], table: [UInt64] = []  // 2^200
        while true {
            // (power + 2^159) >> 160: bit 159 is bit 31 of the third word
            let (third, over) = power[2].addingReportingOverflow(1 << 31)
            let weight = third >> 32 | (power[3] &+ (over ? 1 : 0)) << 32
            if weight == 0 { break }
            table.append(weight)
            var product = [UInt64](repeating: 0, count: 8)
            for i in 0 ..< 4 {
                var carry: UInt64 = 0
                for j in 0 ..< 4 {
                    let (high, low) = power[i].multipliedFullWidth(by: step[j])
                    let (sum, first) = product[i + j].addingReportingOverflow(low)
                    let (all, second) = sum.addingReportingOverflow(carry)
                    product[i + j] = all
                    carry = high &+ (first ? 1 : 0) &+ (second ? 1 : 0)
                }
                product[i + 4] = carry
            }
            for i in 0 ..< 4 { power[i] = product[i + 3] >> 8 | product[i + 4] << 56 }  // >> 200
        }
        var bytes = Data(capacity: table.count * 8)
        for weight in table { withUnsafeBytes(of: weight.littleEndian) { bytes.append(contentsOf: $0) } }
        let digits = SHA256.hash(data: bytes).prefix(8).map { String(format: "%02x", $0) }.joined()
        return digits == tableIs ? table : nil
    }()

    /// A temperature as the whole number of 2^-10 it is taken to: halves upward, never under one, never over
    /// `hottest`. Comparing a 64-bit floating-point number, multiplying it by a power of two, adding a half and
    /// dropping the fraction are all exact, so every device that is sent the same number takes the same.
    static func temperature(of given: Double) throws -> Int {
        guard given.isFinite, given > 0 else { throw Refused.engine("a temperature to choose by chance at is a number above 0, not \(given)") }
        if given >= Double(hottest >> temperatureBits) { return hottest }
        return max(Int((given * Double(1 << temperatureBits) + 0.5).rounded(.down)), 1)
    }

    /// The token drawn from one position's scores (whole numbers of 2^-12) at a temperature as `temperature(of:)`
    /// gives it, by the number drawn for the position.
    static func chosen(_ row: UnsafeBufferPointer<Int32>, temperature: Int, seed: UInt64, position: UInt64) throws -> Int {
        guard let table = weights else { throw Refused.engine("this device's table of weights is not the reference's: it draws nothing by it") }
        guard var best = row.first else { throw Refused.engine("no scores to draw a token from") }
        for score in row where score > best { best = score }
        let top = Int64(best), unit = Int64(2 << temperatureBits), heat = Int64(temperature), twice = 2 * heat
        let weight = { (score: Int32) -> UInt64 in  // (how far under the best, over the temperature, to 2^-12, halves upward)
            let under = Int(((top - Int64(score)) * unit + heat) / twice)
            return under < table.count ? table[under] : 0
        }
        var total: UInt64 = 0  // (under 2^58: so many tokens, none over 2^40)
        for score in row { total += weight(score) }
        let at = drawn(seed: seed, position: position).multipliedFullWidth(by: total).high
        var running: UInt64 = 0
        for (token, score) in row.enumerated() {
            running += weight(score)
            if running > at { return token }
        }
        return row.count - 1  // (never: the last running total is the total, which is above any share of it)
    }
}
