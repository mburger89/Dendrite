import Testing
@testable import dendrite_check

/// Putting a case together from llama.cpp's steps of one row each (`capture --rows 1`), on made-up values.
@Suite struct SingleRowTests {
    private func row(_ i: Float, _ more: [String: RowTensor] = [:]) -> [String: RowTensor] {
        // Two channels: three columns of history, then this row's own.
        var row: [String: RowTensor] = [
            "3.output": RowTensor(shape: [1, 2], values: [i, i + 0.5]),
            "0.gdn_out": RowTensor(shape: [1, 2, 1], values: [i, i]),
            "0.conv_input": RowTensor(shape: [2, 4], values: [i - 3, i - 2, i - 1, i, 10 + i - 3, 10 + i - 2, 10 + i - 1, 10 + i]),
            "0.state_conv": RowTensor(shape: [3, 1], values: [i - 3, i - 2, i - 1]),
            "0.state_recurrent": RowTensor(shape: [1], values: [i]),
            "0.state_out": RowTensor(shape: [1], values: [i + 1]),
            "0.k": RowTensor(shape: [1, 1], values: [20 + i]), "0.v": RowTensor(shape: [1, 1], values: [30 + i]),
            "0.decay": RowTensor(shape: [1, 1], values: [40 + i]), "0.beta": RowTensor(shape: [1, 1], values: [50 + i]),
            "3.state_k": RowTensor(shape: [Int(i), 1], values: (0..<Int(i)).map { Float($0) }),
        ]
        row.merge(more) { $1 }
        return row
    }

    @Test func rowsStandOneBehindAnother() throws {
        var builder = CaseBuilder()
        try builder.add(row(3, ["output.logits": RowTensor(shape: [1, 2], values: [7, 8])]))
        try builder.add(row(4))
        try builder.add(row(5, ["output.logits": RowTensor(shape: [1, 2], values: [9, 10])]))
        let built = try builder.finished(keepsPending: false)
        #expect(built["3.output"] == RowTensor(shape: [3, 2], values: [3, 3.5, 4, 4.5, 5, 5.5]))
        #expect(built["0.gdn_out"]?.shape == [3, 2, 1])
        // Only the rows that have scores kept them.
        #expect(built["output.logits"] == RowTensor(shape: [2, 2], values: [7, 8, 9, 10]))
    }

    /// The convolution's input runs along the rows in each channel: the history once, then every row's column.
    @Test func theConvolutionsInputGrowsByColumns() throws {
        var builder = CaseBuilder()
        try builder.add(row(3))
        try builder.add(row(4))
        let built = try builder.finished(keepsPending: false)
        #expect(built["0.conv_input"] == RowTensor(shape: [2, 5], values: [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]))
    }

    @Test func theStateIsThatBeforeTheFirstRowAndAfterTheLast() throws {
        var builder = CaseBuilder()
        try builder.add(row(3))
        try builder.add(row(4))
        let built = try builder.finished(keepsPending: false)
        #expect(built["0.state_conv"] == RowTensor(shape: [3, 1], values: [0, 1, 2]))
        #expect(built["0.state_recurrent"] == RowTensor(shape: [1], values: [3]))
        #expect(built["3.state_k"] == RowTensor(shape: [3, 1], values: [0, 1, 2]))
        #expect(built["0.state_out"] == RowTensor(shape: [1], values: [5]))
    }

    /// `c5`'s rows stay pending in the capture it stands for, so what it commits is the state before them.
    @Test func rowsThatStayPendingAreNotCommitted() throws {
        var builder = CaseBuilder()
        try builder.add(row(3))
        try builder.add(row(4))
        #expect(try builder.finished(keepsPending: true)["0.state_out"] == RowTensor(shape: [1], values: [3]))
    }

    /// `r5` in the capture it stands for: the state from before `c5`, `c5`'s rows to apply, and their commit.
    @Test func theCaseAfterPendingRowsCarriesThem() throws {
        var first = CaseBuilder()
        try first.add(row(3))
        try first.add(row(4))
        var second = CaseBuilder()
        try second.add(row(5))
        let built = try second.finished(keepsPending: true, applying: try first.finished(keepsPending: true))
        #expect(built["0.state_recurrent"] == RowTensor(shape: [1], values: [3]))
        #expect(built["0.pend_k"] == RowTensor(shape: [2, 1], values: [23, 24]))
        #expect(built["0.pend_v"]?.values == [33, 34])
        #expect(built["0.pend_decay"]?.values == [43, 44])
        #expect(built["0.pend_beta"]?.values == [53, 54])
        #expect(built["0.state_out"] == RowTensor(shape: [1], values: [5]))
        #expect(built["0.state_conv"] == RowTensor(shape: [3, 1], values: [2, 3, 4]))
    }

    /// Read one at a time, llama.cpp holds nothing back: a row that starts from anything but what the last one left,
    /// or that replays one, is not such a reading.
    @Test func aRowThatDoesNotFollowTheLastIsRefused() throws {
        var builder = CaseBuilder()
        try builder.add(row(3))
        #expect(throws: (any Error).self) { try builder.add(row(7)) }
        #expect(throws: (any Error).self) {
            try builder.add(row(4, ["0.pend_k": RowTensor(shape: [1, 1], values: [1])]))
        }
    }
}
