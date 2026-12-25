# Troubleshooting

<!-- agent-hint
covers: causes of a missing, wrong or unwanted match
source: ovos_markov_pipeline/__init__.py, ovos_markov_pipeline/domain_engine.py
generated: no
verify: python3 docs/check_examples.py
see: concepts.md, pipeline.md
-->

This page lists the causes of a match result that you do not expect. To see which intents the
plugin received, send `intent.service.markov.manifest.get` on the bus. The list also holds
intents in a language that has no engine, and those intents never match.

## Nothing matches

- The stage IDs are not in `intents.pipeline`.
- The plugin did not train. It trains on `mycroft.skills.train`, or at each registration with
  `instant_train: true`.
- The plugin removed an intent, and no training came after that.
- The utterance has fewer than `order` words, or more than `max_words` words.
- No `lang` or `secondary_langs` entry has the language code of the intent. The region can
  differ: an `en-GB` intent can go to an `en-US` engine.
- There are many intents and the confidence stays below the thresholds. See
  [Calibration](calibration.md).

## The wrong intent matches

- `kneser_ney` is `true`, the default. Set it to `false`
  ([issue #14](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/14)).
- The utterance has exactly `order` words and `char_fallback` is `false`, so all intents get
  the same confidence.
- The samples have `order` words or fewer, so they add nothing to the chain of that order.
- Two intents use almost the same words. Add samples that differ.

## Unrelated utterances match

- One intent is registered, or a domain of the domain pipeline has one intent. That intent gets
  confidence 1.0.
- The utterance holds only unknown words and there are three intents or fewer. The best intent
  then gets a confidence above the default `conf_low`.

## Other effects

| What you see | Cause |
|---|---|
| An intent is disabled for all satellites and sessions. | [Issue #20](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/20) |
| A skill gets no slot value. | The plugin extracts no slot values. An intent transformer such as `ovos-keyword-template-matcher` must add them, and it is absent or found no value. |
| An intent with `required_slots` matches, but its handler does not run. | `ovos-core` checks these slots before the intent transformers run. It ignores the match unless the session context fills each required slot. |
| Stemming has no effect. | The `stem` extra is absent, or the language has no stemmer. |
| The log says `Confidence thresholds not ordered`. | `conf_low <= conf_med <= conf_high` is false. |

---
[← Benchmark](benchmark.md) · [Home](index.md)
