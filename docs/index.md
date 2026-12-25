# ovos-markov-pipeline-plugin documentation

<!-- agent-hint
covers: the flow of a match and the list of pages
source: ovos_markov_pipeline/
generated: no
verify: python3 docs/check_examples.py
see: ../README.md
-->

The plugin finds the intent whose example sentences have word sequences most like the utterance.

```mermaid
flowchart LR
    U[Utterance] --> N[Normalize and split into words]
    N --> P[Perplexity under the chain of each intent]
    P --> C[Confidence: softmax over all intents]
    C --> T{Above the stage threshold?}
    T -- yes --> M[Match]
    T -- no --> X[No match]
```

For install, configuration and a first Python example, read the [README](../README.md).

| Page | What you get there |
|---|---|
| [How it matches](concepts.md) | What a chain learns, how a score becomes a confidence, and what the scores cannot do. |
| [Configuration](configuration.md) | How to choose values, and which languages have stemming. |
| [Pipeline and bus messages](pipeline.md) | Entry points, match rules, training and bus messages. |
| [Domain pipeline](domain_engine.md) | The variant that selects a skill first and then an intent. |
| [Calibration](calibration.md) | How to measure accuracy and find a threshold with labelled data. |
| [Slot extraction](entities.md) | The `SlotExtractor` class for your own code. |
| [Model files](caching.md) | The `IntentCache` class, which saves a chain as an ONNX file. |
| [Benchmark](benchmark.md) | How to compare the engine with a fuzzy matcher on your machine. |
| [Troubleshooting](troubleshooting.md) | Causes of a missing or wrong match. |
