import DendriteMetal
import Foundation

/// One `dendrite-proof` command. A new one is a new file in this folder and its line in main.swift.
protocol ProofCommand {
    static var name: String { get }
    static var usage: String { get }
    /// The options the command takes that are followed by a value, such as `--gb`. Any other is refused.
    static var valueOptions: Set<String> { get }
    /// The options that stand alone, such as `--no-search`.
    static var flags: Set<String> { get }
    /// Unless false, the command only starts under the GPU lock (see `TimedRuns.requireGPULock`).
    static var measuresSpeed: Bool { get }
    static func run(_ arguments: [String]) throws
}

extension ProofCommand {
    static var measuresSpeed: Bool { true }

    /// Refuses anything the command does not take, so that a mistyped option cannot quietly start a long run.
    static func check(_ arguments: [String]) throws {
        var rest = arguments[...]
        while let argument = rest.popFirst() {
            if flags.contains(argument) { continue }
            guard valueOptions.contains(argument) else {
                throw ProofFailure("unknown option or argument '\(argument)'\nusage: dendrite-proof \(usage)")
            }
            guard let value = rest.popFirst(), !value.hasPrefix("--") else {
                throw ProofFailure("\(argument) needs a value")
            }
        }
    }
}

struct ProofFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// The value after `--name`, or nil if the flag is not there.
func option(_ name: String, in arguments: [String]) throws -> String? {
    guard let at = arguments.firstIndex(of: "--\(name)") else { return nil }
    guard at + 1 < arguments.count else { throw ProofFailure("--\(name) needs a value") }
    return arguments[at + 1]
}

func runProof(_ commands: [any ProofCommand.Type]) {
    let arguments = Array(CommandLine.arguments.dropFirst())
    let help = arguments.contains { $0 == "--help" || $0 == "-h" }
    guard let command = commands.first(where: { $0.name == arguments.first }) else {
        print("usage: dendrite-proof <command> [options]")
        for command in commands { print("  \(command.usage)") }
        exit(help ? 0 : 2)
    }
    if help {
        print("usage: dendrite-proof \(command.usage)")
        exit(0)
    }
    setvbuf(stdout, nil, _IOLBF, 0)  // So that a long run shows its lines as it goes.
    do {
        // All of this comes before the command, which is the first to touch the GPU.
        let rest = Array(arguments.dropFirst())
        try command.check(rest)
        if command.measuresSpeed { try TimedRuns.requireGPULock() }
        try command.run(rest)
    } catch {
        FileHandle.standardError.write(Data("dendrite-proof \(command.name): \(error)\n".utf8))
        exit(1)
    }
}
