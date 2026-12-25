# Model files

<!-- agent-hint
covers: the IntentCache class
source: ovos_markov_pipeline/cache.py, test/unittests/test_cache.py
generated: no
verify: python3 docs/check_examples.py
see: concepts.md
-->

`IntentCache` saves a trained `MarkovChain` as an ONNX file with a vocabulary file, and loads
it as a `MarkovONNXRuntime`. The pipeline and the engine do not use this class. A restart of
OVOS trains all chains again.

```python
from markovonnx import MarkovChain, Vocabulary

from ovos_markov_pipeline.cache import IntentCache

sequences = [["set", "a", "timer"], ["start", "a", "timer"]] * 10
vocab = Vocabulary()
vocab.build_from_sequences(sequences)
chain = MarkovChain(order=1, vocab=vocab, smoothing=1e-5)
chain.fit(sequences)

cache = IntentCache("markov-cache")
cache.save_intent("timer:set_timer", chain)

runtime = cache.load_intent("timer:set_timer", order=1)
probs = runtime.predict_probs(["set"])  # probability of each next word
```

| Method | Effect |
|---|---|
| `save_intent(intent_name, model)` | Writes `<name>.onnx` and `<name>_vocab.json`. |
| `load_intent(intent_name, order)` | Returns a `MarkovONNXRuntime`, or `None`. |
| `has_intent(intent_name)` | Tells if the ONNX file exists. |
| `remove_intent(intent_name)` | Deletes the two files of an intent. |
| `clear()` | Deletes each `*.onnx` and `*_vocab.json` file in the directory. |

- The class makes the directory if it does not exist.
- In a file name, `:` becomes `__` and `/` becomes `_`.
- `save_intent` and `load_intent` log a failure and raise no error.
- Pass to `load_intent` the `order` of the saved chain.
- The file holds only the chain of that order, with no shorter contexts for `backoff`.
- No method of the engine accepts a loaded runtime. Your code must compute the score.

---
[← Slot extraction](entities.md) · [Home](index.md) · [Benchmark →](benchmark.md)
