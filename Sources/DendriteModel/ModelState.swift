// What a model remembers, in the two parts a checkpoint and a saved chat are made of: rows, the stored keys and values
// of one token after another, and a fixed part, which is what a model with running state holds beside them.

/// A model that can go back, and give and take what it remembers. Bytes that it takes give scores bit-equal to those of
/// the model that gave them. Copies are made by the CPU: only between steps.
///
/// The preconditions guard against programming errors; `canTake` answers for bytes that come from outside.
///
/// After a failed step, `reset()` comes first: before `rewind`, `takeFixed` or `takeRows`, which would let the model
/// go on from a memory that the step may have half written.
package protocol StatefulModel: LanguageModel {
    /// Whether `rewind` can go back to any position. Else going back means taking a fixed part kept at that position.
    var rewindsFreely: Bool { get }
    /// Differs wherever a row or the fixed part would mean something else. Not by the context's length.
    var stateFormat: String { get }
    var rowBytes: Int { get }
    /// 0 for a model that rewinds freely; the same at every position.
    var fixedBytes: Int { get }
    /// The lengths of all the buffers that the model keeps resident for the GPU.
    var heldBytes: Int { get }
    /// Only for a model that rewinds freely, to a position from 0 to the present one.
    func rewind(to position: Int)
    /// The rows of `positions`, into `bytes` of `positions.count * rowBytes`.
    func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer)
    /// The fixed part of the present position, into `bytes` of `fixedBytes`.
    func copyFixed(to bytes: UnsafeMutableRawBufferPointer)
    /// Whether these bytes can be the fixed part of `position`: safe to ask of any bytes.
    func canTake(fixed: UnsafeRawBufferPointer, position: Int) -> Bool
    /// Goes to `position`, whose rows are in the caches already, with the fixed part that was copied there. Until the
    /// next step there is nothing to `keep`.
    func takeFixed(_ bytes: UnsafeRawBufferPointer, position: Int)
    /// Stores rows 0 up to `count`, given in runs of whole rows that follow each other. `takeFixed` comes next, or for
    /// a model that rewinds freely `rewind`.
    func takeRows(_ runs: [UnsafeRawBufferPointer], count: Int)
}
