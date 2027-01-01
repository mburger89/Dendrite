import Darwin
import DendriteMetal
import Foundation
import Metal

// What the tests of closing look at, each in a process of its own, as the other tests make and free GPU memory at the
// same time.
//
// Metal's total alone says little. What was seen: opening a model beside other work makes one region of Metal's double
// in size, with 16 to 96 KB of it in memory. A program with plain Metal calls did not show it, and which call triggers
// it is not known. Metal also counted buffers for some time after their last reference. So the tests ask two things.
// Nothing of ours is left: every buffer that was on the residency set is gone, and the file is not mapped. And Metal's
// total stays near where it started and does not grow with the rounds.

/// How a child is to fail on purpose, to show that the checks find it.
enum Leak: Sendable {
    case none
    /// Keeps the smallest buffer of each model that was on the residency set.
    case resident
    /// Keeps a new buffer of one page each round.
    case page
}

/// Waits, for at most a few seconds, for what Metal does when it gets to it.
func settles(_ holds: () -> Bool) -> Bool {
    let end = Date(timeIntervalSinceNow: 3)
    while !holds() {
        guard Date() < end else { return false }
        Thread.sleep(forTimeInterval: 0.01)
    }
    return true
}

/// How many parts of this process's memory are mapped from the file.
func mappings(of url: URL) -> Int {
    guard let real = realpath(url.path, nil) else { return -1 }
    defer { free(real) }
    var path = [CChar](repeating: 0, count: Int(PATH_MAX))
    var address: vm_address_t = 0, found = 0
    while true {
        var size: vm_size_t = 0, object: mach_port_t = 0
        var info = vm_region_basic_info_data_64_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<Int32>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: Int32.self, capacity: Int(count)) {
                vm_region_64(mach_task_self_, &address, &size, VM_REGION_BASIC_INFO_64, $0, &count, &object)
            }
        }
        guard result == KERN_SUCCESS else { return found }
        if proc_regionfilename(getpid(), UInt64(address), &path, UInt32(path.count)) > 0, strcmp(path, real) == 0 {
            found += 1
        }
        address += size
    }
}

/// Why Metal's totals, one read after each closing, show that something is held, or nil. `model` is what the model held.
///
/// Half of the model is room for the next doubling of the region that was seen to grow; a model or a buffer that is
/// kept is found by the weak references. A single step, as that doubling is, raises the total once; what each round
/// leaves behind raises it in every round. So it grows with the rounds where more than half of them end a page or more
/// above the one before.
func heldOn(_ totals: [Int], before: Int, model: Int) -> String? {
    if totals.contains(where: { $0 > before + model / 2 }) {
        return "held after closing: \(before) then \(totals), of a model of \(model)"
    }
    let rises = zip(totals, totals.dropFirst()).count { $1 - $0 >= Int(getpagesize()) }
    guard rises <= (totals.count - 1) / 2 else {
        return "it grows: \(rises) of \(totals.count - 1) rounds rose: \(totals)"
    }
    return nil
}

/// What a child keeps to fail on purpose.
struct Leaking {
    let leak: Leak
    private var kept: [AnyObject] = []

    init(_ leak: Leak) { self.leak = leak }

    mutating func keep(of residents: [Resident], device: any MTLDevice) {
        switch leak {
        case .none: break
        case .resident:
            let smallest = residents.filter { $0.bytes > 0 }.min { $0.bytes < $1.bytes }
            if let object = smallest?.object { kept.append(object) }
        case .page:
            if let page = device.makeBuffer(length: Int(getpagesize()), options: .storageModeShared) { kept.append(page) }
        }
    }
}
