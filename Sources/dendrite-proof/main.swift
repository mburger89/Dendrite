// dendrite-proof: the measurements of the first proof, and writing with the model; one command per file in Commands/.
let commands: [any ProofCommand.Type] = [
    AttentionLayerTiming.self,
    Bandwidth.self,
    ChatCheck.self,
    Compare.self,
    CopyRounds.self,
    LoadTime.self,
    OnOffReport.self,
    SettingsReport.self,
    WeightBytes.self,
    GuessReport.self,
    GuessRun.self,
    GuessSpeed.self,
    GuessTime.self,
    LayerTiming.self,
    MatMulCommand.self,
    QuickHeadCommand.self,
    Rounds.self,
    Speed.self,
    SpeedReport.self,
    Write.self,
]

runProof(commands)
