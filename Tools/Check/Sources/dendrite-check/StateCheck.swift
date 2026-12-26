/// Fails unless the state saved with a case is what the steps before it (`before`, oldest first) must have left behind, so
/// that a tensor taken from the wrong layer cannot pass as state.
func checkState(_ saved: CapturedCase, after before: [CapturedCase], guessingLayer: Int?) throws {
    func same(_ name: String, _ expected: [Float]) throws {
        let values = try saved.values(name)
        guard values == expected else {
            throw CheckError("\(saved.index.case): \(name) is not what the steps before it left (relative error "
                + "\(values.count == expected.count ? String(relativeError(values, expected)) : "-, \(values.count) values for \(expected.count)"))")
        }
    }
    guard let first = before.first, let last = before.last else {
        // From empty: nothing stored.
        for name in ["0.state_conv", "0.state_recurrent"] where saved.has(name) {
            guard try saved.values(name).allSatisfy({ $0 == 0 }) else { throw CheckError("\(saved.index.case): \(name) is not zero") }
        }
        return
    }
    for layer in ["3"] + (guessingLayer.map { ["\($0)"] } ?? []) {
        for part in ["k", "v"] {
            // The cache holds f16.
            let rows = try before.flatMap { try $0.values("\(layer).\(part)") }
            try same("\(layer).state_\(part)", rows.map { Float(Float16($0)) })
        }
    }
    // The conv history is the last three raw qkv rows.
    let width = try saved.shape("0.state_conv")[1]
    try same("0.state_conv", Array(try before.flatMap { try $0.values("0.qkv") }.suffix(3 * width)))
    // Only the first step's state is committed; what follows it stays pending.
    try same("0.state_recurrent", try first.values("0.state_out"))
    if before.count > 1 {
        for part in ["k", "v", "decay", "beta"] { try same("0.pend_\(part)", try last.values("0.\(part)")) }
    }
}
