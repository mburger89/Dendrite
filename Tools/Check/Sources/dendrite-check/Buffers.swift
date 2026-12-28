// A buffer's base address is optional only because an empty buffer may have none. The callers know theirs hold
// something, so the one trap for that is here, with words that say what was missing.

extension UnsafeBufferPointer {
    /// The first element's address. Only for buffers that are known not to be empty.
    @inline(__always) var base: UnsafePointer<Element> {
        guard let baseAddress else { preconditionFailure("an empty buffer has no base address") }
        return baseAddress
    }
}

extension UnsafeMutableBufferPointer {
    /// The first element's address. Only for buffers that are known not to be empty.
    @inline(__always) var base: UnsafeMutablePointer<Element> {
        guard let baseAddress else { preconditionFailure("an empty buffer has no base address") }
        return baseAddress
    }
}

extension UnsafeRawBufferPointer {
    /// The first byte's address. Only for buffers that are known not to be empty.
    @inline(__always) var base: UnsafeRawPointer {
        guard let baseAddress else { preconditionFailure("an empty buffer has no base address") }
        return baseAddress
    }
}
