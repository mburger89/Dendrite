import Foundation
import llama

/// The top-scoring token, of all of them or of an allowed list only; the first one wins a tie.
func bestToken(_ scores: UnsafeBufferPointer<Float>, allowed: [Int]?) -> Int {
    guard let allowed, let start = allowed.first else {
        var top = 0
        for i in 1..<scores.count where scores[i] > scores[top] { top = i }
        return top
    }
    var top = start
    for i in allowed where scores[i] > scores[top] || (scores[i] == scores[top] && i < top) { top = i }
    return top
}

/// `size` tokens: all the special ones, then the earliest ids. In a BPE vocabulary like Qwen's the ids are the 256 byte tokens
/// and then the merges in the order they were learned, so early ids are roughly the frequent ones.
func firstTokens(_ size: Int, special: [Int]) -> [Int] {
    var chosen = Set(special)
    var id = 0
    while chosen.count < size {
        chosen.insert(id)
        id += 1
    }
    return chosen.sorted()
}

/// `size` tokens: those in `always`, then the most counted, then, when the corpus has not enough, the earliest ids.
func countedTokens(_ size: Int, counts: [Int], always: [Int]) -> [Int] {
    var chosen = Set(always)
    for id in counts.indices.filter({ counts[$0] > 0 }).sorted(by: { counts[$0] != counts[$1] ? counts[$0] > counts[$1] : $0 < $1 }) {
        if chosen.count >= size { break }
        chosen.insert(id)
    }
    var id = 0
    while chosen.count < size {
        chosen.insert(id)
        id += 1
    }
    return chosen.sorted()
}

/// The time of one guess with an output table of `rows` of its `of` rows: the output is taken to cost in proportion to its
/// rows, the rest of the guess to stay. An estimate.
func guessCost(guess: Double, output: Double, rows: Int, of total: Int) -> Double {
    guess - output + output * Double(rows) / Double(total)
}

/// Milliseconds per written token at each depth: a check of depth + 1 rows, depth guesses and `reading`, over the tokens
/// such a round writes. `checks[i]` is the check of i + 1 rows; `tokens[d - 1]` the tokens per round at depth d.
func costPerToken(checks: [Double], guess: Double, reading: Double = 0, tokens: [Double]) -> [Double] {
    tokens.enumerated().map { i, tokens in (checks[i + 1] + Double(i + 1) * guess + reading) / tokens }
}

/// The special tokens: control and user-defined ones.
func specialTokens(_ vocabulary: OpaquePointer) -> [Int] {
    (0..<Int(llama_vocab_n_tokens(vocabulary))).filter {
        let attr = llama_vocab_get_attr(vocabulary, llama_token($0)).rawValue
        return attr & (LLAMA_TOKEN_ATTR_CONTROL.rawValue | LLAMA_TOKEN_ATTR_USER_DEFINED.rawValue) != 0
    }
}

/// Counts the tokens of every source and documentation file under `directories` and writes the `size` most frequent ids,
/// with the special and byte tokens, one to a line. Reads the vocabulary only.
func countList(modelPath: String, directories: [URL], size: Int, out: URL) throws {
    llama_log_set({ _, _, _ in }, nil)
    llama_backend_init()
    defer { llama_backend_free() }
    var params = llama_model_default_params()
    params.vocab_only = true
    let model = try require(llama_model_load_from_file(modelPath, params), "could not load the vocabulary")
    defer { llama_model_free(model) }
    let vocabulary = try require(llama_model_get_vocab(model), "no vocabulary")

    let kinds: Set<String> = ["swift", "c", "h", "cpp", "hpp", "m", "mm", "metal", "md"]
    var counts = [Int](repeating: 0, count: Int(llama_vocab_n_tokens(vocabulary)))
    var files = 0, bytes = 0, tokens = 0
    for directory in directories {
        let walk = try require(FileManager.default.enumerator(at: directory, includingPropertiesForKeys: [.isRegularFileKey],
                                                              options: [.skipsHiddenFiles]), "cannot read \(directory.lastPathComponent)")
        for case let url as URL in walk where kinds.contains(url.pathExtension.lowercased()) {
            // A file that is not text, or a generated one of over 1 MB, would only skew the counts.
            guard let data = try? Data(contentsOf: url), data.count > 0, data.count <= 1_000_000,
                  let text = String(data: data, encoding: .utf8) else { continue }
            var ids = [llama_token](repeating: 0, count: data.count + 8)
            let n = llama_tokenize(vocabulary, text, Int32(data.count), &ids, Int32(ids.count), false, false)
            guard n > 0 else { continue }
            for id in ids[0..<Int(n)] { counts[Int(id)] += 1 }
            files += 1
            bytes += data.count
            tokens += Int(n)
        }
    }
    let always = specialTokens(vocabulary) + Array(0..<256)
    let list = countedTokens(size, counts: counts, always: always)
    try list.map(String.init).joined(separator: "\n").write(to: out, atomically: true, encoding: .utf8)
    print("files \(files), bytes \(bytes), tokens \(tokens), distinct \(counts.filter { $0 > 0 }.count), list \(list.count)")
}
