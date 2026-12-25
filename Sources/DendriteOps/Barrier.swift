import Metal

extension MTLComputeCommandEncoder {
    /// Put between a dispatch and one that reads what it wrote. A serial encoder keeps that order by itself; on a
    /// concurrent one this is the barrier that does.
    public func orderAfterEarlierDispatches() {
        if dispatchType == .concurrent { memoryBarrier(scope: .buffers) }
    }
}
