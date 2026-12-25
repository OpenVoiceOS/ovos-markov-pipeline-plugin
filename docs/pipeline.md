# Pipeline and bus messages

<!-- agent-hint
covers: entry points, stage IDs, match rules, training, intent removal and bus messages
source: ovos_markov_pipeline/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: domain_engine.md, concepts.md
-->

This page tells a developer what the plugin reads from the bus, when it trains and what a match
holds.

## Entry points

The package registers two `opm.pipeline` entry points.

| Entry point | Class | Config key |
|---|---|---|
| `ovos-markov-pipeline-plugin` | `MarkovPipeline` | `intents.ovos-markov-pipeline-plugin` |
| `ovos-markov-domain-pipeline-plugin` | `DomainMarkovPipeline` | `intents.ovos-markov-domain-pipeline-plugin` |

Both classes are confidence matchers. OVOS makes three stages from each entry point, with the
suffixes `-high`, `-medium` and `-low`. Put the stage IDs in `intents.pipeline`.

## Match rules

For each stage, the plugin does these steps:

1. It selects the engine for the language of the utterance. Without an engine, or without a
   training, there is no match.
2. It skips each utterance with more than `max_words` words.
3. It scores each utterance. It leaves out the intents and skills that the session blacklists.
4. It leaves out the disabled intents. A disabled intent still takes its share of the
   confidence.
5. It accepts the best intent when the confidence is above the threshold of the stage.

A match holds these values:

| Field | Value |
|---|---|
| `match_type` | The intent name. |
| `skill_id` | The part of the intent name before the first `:`, or the full name. |
| `utterance` | The first utterance that step 2 keeps, also when a different one got the best score. |
| `match_data` | `utterance` and `confidence`. |

The plugin extracts no slot values. In OVOS, an intent transformer such as
`ovos-keyword-template-matcher` can add them to `message.data` after the match. Without such a
transformer, a skill gets no slot value from the utterance.

A transformer does not help an intent that declares `required_slots`. `ovos-core` checks these
slots before the transformers run, and it ignores the match when a required slot has no value.
Only a value from the session context can then fill the slot.

## Training

The plugin trains when it gets `mycroft.skills.train`. `ovos-core` sends that message after it
loads skills. After the first training, each registration trains the engine again. With
`instant_train: true`, each registration trains from the start. With `online_learning: true`, a
match above `conf_high` also trains. Otherwise a match request does not start a training.

The removal of an intent marks each engine as not trained. The plugin then matches nothing
until the next registration or `mycroft.skills.train` message.

## Messages that the plugin reads

| Message | Effect |
|---|---|
| `padatious:register_intent` | Registers an intent from `samples` or `file_name`. |
| `ovos.intent.register.template` | Registers an intent from `samples`. |
| `detach_intent` | Removes one intent by `intent_name`. |
| `ovos.intent.deregister` | Removes one intent of a skill. |
| `detach_skill` | Removes all intents of a `skill_id`. |
| `ovos.skill.deregister` | Removes all intents of a `skill_id`. |
| `ovos.intent.enable` | Enables a disabled intent. |
| `ovos.intent.disable` | Disables an intent and keeps its samples. |
| `mycroft.skills.train` | Trains the engines that have changes. |
| `intent.service.markov.manifest.get` | Asks for the list of registered intents. |

The plugin does not read keyword registrations or entity registrations. It ignores the
blacklist and the required keywords of a registration.

The `padatious:register_intent` message uses `name` as sent. It takes `skill_id` from the data,
then from the context, and else uses `anonymous_skill`. A registration without `name` is
refused.

The `ovos.*` messages take `skill_id` from the data only. The intent name becomes
`skill_id:intent_name`. A message without `skill_id` or, for one intent, without `intent_name`
is refused. So the two registration paths can store one intent under two names
([issue #17](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/17)).

`ovos.intent.disable` acts on all sessions
([issue #20](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/20)).

## Messages that the plugin sends

| Message | When |
|---|---|
| `mycroft.skills.trained` | After a `mycroft.skills.train` message, or after a registration that trains. The training of `online_learning` sends no message. |
| `intent.service.markov.manifest` | As the reply to `intent.service.markov.manifest.get`. |

The reply holds the list in `intents`. The list can hold one name more than one time.

---
[← Configuration](configuration.md) · [Home](index.md) · [Domain pipeline →](domain_engine.md)
