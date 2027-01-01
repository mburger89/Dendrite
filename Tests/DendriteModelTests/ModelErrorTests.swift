import DendriteModel
import Testing

struct ModelErrorTests {
    /// The text knows no key of any architecture: the values that were tried come from whoever throws.
    @Test func anUntriedValueNamesWhatItsThrowerTried() {
        let several = "\(ModelError.unsupportedValue(key: "some.count", expected: 24, found: 32, tried: [16, 24]))"
        #expect(several == "some.count is 32; only 16 or 24 is supported")
        let one = "\(ModelError.unsupportedValue(key: "qwen35.attention.head_count", expected: 24, found: 32))"
        #expect(one == "qwen35.attention.head_count is 32; only 24 is supported")
    }

    @Test func aSettingThatIsNotANumberIsNamed() {
        let message = "\(ModelError.unsupportedSetting(key: "rope.scaling.type", found: "linear"))"
        #expect(message == "rope.scaling.type is linear, which is not supported")
    }
}
