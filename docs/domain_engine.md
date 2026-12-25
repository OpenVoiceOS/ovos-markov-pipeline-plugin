# Domain pipeline

<!-- agent-hint
covers: DomainMarkovPipeline and DomainMarkovIntentEngine, the two-stage match and its limits
source: ovos_markov_pipeline/domain_engine.py, ovos_markov_pipeline/__init__.py, test/unittests/test_domain_pipeline.py
generated: no
verify: python3 docs/check_examples.py
see: pipeline.md, concepts.md
-->

This page describes the variant that selects a skill first and then an intent of that skill.
Each group of intents is a domain. The domain name is the part of the intent name before the
first `:`. A name without `:` is its own domain.

## Enable it

```json
{
  "intents": {
    "pipeline": [
      "ovos-stop-pipeline-plugin-high",
      "ovos-converse-pipeline-plugin",
      "ovos-markov-domain-pipeline-plugin-high",
      "ovos-fallback-pipeline-plugin-high",
      "ovos-markov-domain-pipeline-plugin-medium",
      "ovos-fallback-pipeline-plugin-medium",
      "ovos-markov-domain-pipeline-plugin-low",
      "ovos-fallback-pipeline-plugin-low"
    ],
    "ovos-markov-domain-pipeline-plugin": {
      "kneser_ney": false
    }
  }
}
```

The domain pipeline accepts the keys of the [flat pipeline](configuration.md), with the same
default values. If `intents.ovos-markov-domain-pipeline-plugin` is absent or empty, it reads
the block of `ovos-markov-pipeline-plugin`.

## Two stages

A router has one chain for each domain, trained on all samples of that domain. The router
selects the domain with the best score. Then the engine of that domain scores its own intents.
Each comparison uses one vocabulary.

The router has no threshold. The confidence of a match compares only the intents of the
selected domain. **A domain with one intent gives confidence 1.0** to each utterance that the
router sends to it and that has at least `order` words. That value passes all three stages,
also for an utterance that has nothing to do with the skill.

## From Python

```python
from ovos_markov_pipeline import DomainMarkovIntentEngine

engine = DomainMarkovIntentEngine(order=1, kneser_ney=False, backoff=False)
engine.register_domain_intent("home", "home:lights_on", [
    "turn on the lights", "lights on please", "switch on the lights"])
engine.register_domain_intent("media", "media:play", [
    "play some music", "put on a song", "start the music"])
engine.train()

print(engine.calc_intent("turn on the lights"))  # ('home:lights_on', 1.0)
print(engine.calc_intent("play some music"))     # ('media:play', 1.0)
```

`calc_intent` and `calc_intents` accept `domain="media"` to skip the router.

## Other limits

- With `online_learning: true`, the first match above `conf_high` leaves the pipeline without a
  complete training. It matches nothing until the next registration or
  `mycroft.skills.train` message.
- If `detach_intent` or `ovos.intent.deregister` removes the last intent of a domain, the
  engine of that language matches nothing. It matches again after two steps. First, you register
  an intent in that domain or remove the skill. Then a training runs.
- `detach_skill` removes the domain whose name is the `skill_id`. An intent name without that
  prefix stays in the engine.

---
[← Pipeline and bus messages](pipeline.md) · [Home](index.md) · [Calibration →](calibration.md)
