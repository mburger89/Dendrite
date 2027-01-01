import Foundation
import Testing

private let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../..").standardizedFileURL

@Test func theSourceIsTheDocuments() throws {
    let document = try String(contentsOf: root.appendingPathComponent("docs/dendrite-interface.md"), encoding: .utf8)
    let opening = try #require(document.range(of: "\n```swift\n"))
    let closing = try #require(document.range(of: "\n```\n", range: opening.upperBound..<document.endIndex))
    let source = try String(contentsOf: root.appendingPathComponent("Sources/DendriteInterface/DendriteInterface.swift"),
                            encoding: .utf8)
    #expect(source == document[opening.upperBound..<closing.lowerBound] + "\n")
}

@Test func theExampleIsThePages() throws {
    let page = try String(contentsOf: root.appendingPathComponent("docs/chats.md"), encoding: .utf8)
    let opening = try #require(page.range(of: "\n```swift\n"))
    let closing = try #require(page.range(of: "\n```\n", range: opening.upperBound..<page.endIndex))
    let source = try String(contentsOf: root.appendingPathComponent("Tests/DendriteTests/ChatsExample.swift"),
                            encoding: .utf8)
    #expect(source == page[opening.upperBound..<closing.lowerBound] + "\n")
}
