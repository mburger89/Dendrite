import Foundation

/// Where this target's kernel files are, for a target that dispatches one of them itself.
public enum OpsKernels {
    public static var bundle: Bundle { .module }
}
