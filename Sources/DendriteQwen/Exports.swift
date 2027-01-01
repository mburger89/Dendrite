// The tokenizer, the sampler and the writing loop live in `DendriteModel`. Whoever imports this module gets them too.
@_exported import DendriteModel

/// The errors of any model, under the name they had when this module held them all.
public typealias QwenError = ModelError
