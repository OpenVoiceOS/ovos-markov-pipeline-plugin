# Slot extraction

<!-- agent-hint
covers: the SlotExtractor class
source: ovos_markov_pipeline/slots.py, test/unittests/test_slots_extra.py
generated: no
verify: python3 docs/check_examples.py
see: pipeline.md
-->

`SlotExtractor` finds slot values in a list of words, for use in your own code. The pipeline
does not call it and extracts no slot values. See
[Match rules](pipeline.md#match-rules).

The class trains one Hidden Markov Model for each intent from tagged sentences. The tags use
the BIO format: `B-<slot>` starts a value, `I-<slot>` continues it, and `O` marks all other
words.

```python
from ovos_markov_pipeline.slots import SlotExtractor

extractor = SlotExtractor()
extractor.add_slot_data(
    "timer.intent",
    utterances=[
        ["set", "a", "timer", "for", "five", "minutes"],
        ["set", "a", "timer", "for", "ten", "minutes"],
        ["set", "a", "timer", "for", "three", "minutes"],
    ],
    bio_tags=[
        ["O", "O", "O", "O", "B-time", "I-time"],
        ["O", "O", "O", "O", "B-time", "I-time"],
        ["O", "O", "O", "O", "B-time", "I-time"],
    ],
)
extractor.train()

slots = extractor.extract("timer.intent", ["set", "a", "timer", "for", "ten", "minutes"])
print(slots.get("time"))  # ten minutes
```

| Method | Effect |
|---|---|
| `add_slot_data(intent_name, utterances, bio_tags)` | Stores the tagged sentences of an intent and replaces earlier ones. |
| `train()` | Trains one model for each intent with data. |
| `extract(intent_name, tokens)` | Returns a `{slot: value}` dict. |
| `remove_intent(intent_name)` | Removes the data and the model of an intent. |

- Give each word one tag.
- Split the text in the same way for training and for extraction.
- `extract` returns an empty dict for an intent without a model. Pass at least one word.
- If a slot occurs two times in one sentence, the dict holds the last value.

---
[← Calibration](calibration.md) · [Home](index.md) · [Model files →](caching.md)
