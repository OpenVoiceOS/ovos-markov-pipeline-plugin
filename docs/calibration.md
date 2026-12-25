# Calibration

<!-- agent-hint
covers: evaluate and find_optimal_thresholds
source: ovos_markov_pipeline/calibration.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md
-->

This page shows how to measure the engine with your own labelled sentences and how to find a
confidence threshold.

```python
from ovos_markov_pipeline import MarkovIntentEngine
from ovos_markov_pipeline.calibration import evaluate, find_optimal_thresholds

engine = MarkovIntentEngine(order=1, kneser_ney=False, backoff=False)
engine.add_intent("weather:get", [
    "what is the weather", "how is the weather",
    "tell me the weather", "what is the forecast"])
engine.add_intent("timer:set", [
    "set a timer", "start a timer",
    "set a countdown", "timer for five minutes"])
engine.train()

eval_data = [
    ("what is the weather today", "weather:get"),
    ("set a timer please", "timer:set"),
]

metrics = evaluate(engine, eval_data)
print(metrics["total"])  # 2

result = find_optimal_thresholds(engine, eval_data, steps=40)
print(result["best_threshold"], result["best_f1"])
```

## evaluate

`evaluate(engine, eval_data)` takes a trained engine and a list of
`(utterance, expected_intent)` pairs. It returns a dict.

| Key | Meaning |
|---|---|
| `accuracy` | Part of the utterances with the correct intent. |
| `precision` | Mean precision over the intents. |
| `recall` | Mean recall over the intents. |
| `f1` | F1 score of the mean precision and the mean recall. |
| `avg_confidence_correct` | Mean confidence of the correct answers. |
| `avg_confidence_incorrect` | Mean confidence of the wrong answers. |
| `total` | Number of pairs. |
| `correct` | Number of correct answers. |

## find_optimal_thresholds

`find_optimal_thresholds(engine, eval_data, steps=20)` tests `steps + 1` thresholds from 0 to 1
and returns the one with the best F1 score.

| Key | Meaning |
|---|---|
| `best_threshold` | The threshold. |
| `best_f1` | F1 score at that threshold. |
| `precision_at_best` | Precision at that threshold. |
| `recall_at_best` | Recall at that threshold. |

The function returns one threshold for the three stages, so choose `conf_high`, `conf_med` and
`conf_low` yourself. It accepts a confidence equal to the threshold, but the pipeline needs a
confidence above the threshold. Each pair needs an expected intent, so the function does not
measure utterances that must match nothing.

---
[← Domain pipeline](domain_engine.md) · [Home](index.md) · [Slot extraction →](entities.md)
