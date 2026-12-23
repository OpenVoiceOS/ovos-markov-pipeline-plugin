# Pipeline integration

This page covers how `MarkovPipeline` plugs into OVOS: the OPM entry point, the
bus protocol it speaks, and the matching API.

## OPM entry point

The plugin is registered as an `opm.pipeline` entry point:

```toml
[project.entry-points."opm.pipeline"]
ovos-markov-pipeline-plugin = "ovos_markov_pipeline:MarkovPipeline"
```

`MarkovPipeline` subclasses `ConfidenceMatcherPipeline`, so OVOS exposes it at
three confidence tiers: `ovos-markov-pipeline-plugin-high`, `-medium` and
`-low`: which are the names placed in the `intents.pipeline` list.

## Construction

```python
MarkovPipeline(bus=None, config=None)
```

- `bus`: an `ovos-bus-client` `MessageBusClient` or a `FakeBus`. OVOS supplies
  the real bus. Tests can pass a `FakeBus`.
- `config`: the plugin config dict. When omitted it is read from
  `Configuration()["intents"]["ovos-markov-pipeline-plugin"]`.

On construction the plugin builds one `MarkovIntentEngine` per configured
language (the core `lang` plus any `secondary_langs`) and subscribes to its bus
messages.

## Bus protocol

### Messages consumed

| Message type                          | Effect                                                      |
| -------------------------------------- | ----------------------------------------------------------- |
| `padatious:register_intent`            | Register an intent and its training samples.                |
| `detach_intent`                        | Remove a single intent by `intent_name`.                    |
| `detach_skill`                         | Remove every intent registered by a `skill_id`.             |
| `ovos.intent.disable`                  | Turn one intent off. The session sets the scope.            |
| `ovos.intent.enable`                   | Turn the intent on again. The session sets the scope.       |
| `mycroft.skills.train`                 | Train all engines that have pending samples.                |
| `intent.service.markov.manifest.get`   | Request the list of registered intents.                     |

`padatious:register_intent` is reused so that skills need no Markov-specific
code: any skill that registers a padatious-style intent is matchable. The
message `data` carries `name`, `samples` (a list of strings) or `file_name`,
`lang`, and `skill_id` (also accepted from `context`). A registration missing
`name` is rejected. One missing `skill_id` is attributed to `anonymous_skill`.

`ovos.intent.disable` turns one intent off, and `ovos.intent.enable` turns it on
again. Both messages have the same fields:

```json
{
  "type": "ovos.intent.disable",
  "data": {"skill_id": "timer.skill", "intent_name": "set_timer"},
  "context": {"session": {"session_id": "kitchen-satellite"}}
}
```

- `skill_id` and `intent_name` are required. Copy both from the `intents` list in `ovos.intent.list.response`, the reply of `ovos-core` to `ovos.intent.list`. There, `intent_name` has no `.intent` suffix and no `skill_id:` prefix: write `set_timer`, not `set_timer.intent` or `timer.skill:set_timer`.
- The plugin gives no error for a name that it does not know. Compare the name with that list before you send the message.
- Both messages act on all languages of the intent. The plugin ignores `lang`.
- `session_id` is the session of the device, such as a satellite. It sets the scope:

| Session in the message | `ovos.intent.disable` | `ovos.intent.enable` |
|---|---|---|
| A named session, such as `kitchen-satellite` | Turns the intent off for that session only | Cancels a disable from that session only |
| `default`, or no session | Turns the intent off for all sessions | Cancels a disable from `default` only |

A skill made with `ovos-workshop` can stop its answers in more sessions than the table shows. See [the limit](#limit-for-skills-made-with-ovos-workshop).

To turn the intent on again, send the enable with the same `session_id` as the disable. An enable from `default` does not cancel a disable from `kitchen-satellite`.

The plugin sends no reply. The intent stays off when the skill sends its registration again. The state ends when the intent is removed or when the plugin restarts, for example with OVOS. A skill reload removes the intents of the skill first, so it turns the intent on again. After a reload or a restart, send the disable again when `ovos.intent.list` shows the intent.

#### Limit for skills made with `ovos-workshop`

With the default bus settings, a disable from one session also stops the answer of the skill in all other sessions. The other sessions still match the intent, as the table shows, but no code of the skill runs. The same happens, in all sessions, to an intent with the same name in another `ovos-workshop` skill.

The cause is outside this plugin. The bus client also sends the disable under its old name, `mycroft.skill.disable_intent`, without the `skill_id`. Each `ovos-workshop` skill that has an intent of that name then removes its handler, the function that answers. An enable for that intent name from any session brings the handlers back.

There are two remedies:

- After a disable from a named session, send an enable for the same intent from `default`. The handlers come back, and the intent stays off in the named session. This enable also cancels an earlier disable from `default`. If the intent must stay off for all sessions, do not send it.
- Set the environment variable `OVOS_BUS_EMIT_LEGACY=false` in each OVOS process and in the tool that sends the disable. The bus clients then stop the copies under all old names, not only this one. First check that no component still listens on an old name.

### Messages emitted

| Message type                       | When                                          |
| ----------------------------------- | ---------------------------------------------- |
| `mycroft.skills.trained`            | After a training pass completes.               |
| `intent.service.markov.manifest`    | Reply to `intent.service.markov.manifest.get`. |

## Matching API

`ConfidenceMatcherPipeline` calls one method per tier:

```python
match_high(utterances, lang, message)   -> IntentHandlerMatch | None
match_medium(utterances, lang, message) -> IntentHandlerMatch | None
match_low(utterances, lang, message)    -> IntentHandlerMatch | None
```

All three delegate to a common scorer with the tier's threshold. The scorer:

1. resolves the closest registered language to `lang`,
2. skips utterances longer than `max_words`,
3. scores each utterance with `MarkovIntentEngine.calc_intents`, honouring the
   session's `blacklisted_intents` and `blacklisted_skills`, and drops the
   intents that are disabled for the session,
4. returns an `IntentHandlerMatch` when the best confidence exceeds the
   threshold, otherwise `None`.

The returned `IntentHandlerMatch` carries `match_type` (the intent name),
`skill_id`, the matched `utterance`, and `match_data` with the `confidence`.

## Training lifecycle

An `RLock` and a `finished_training_event` guard training, so concurrent
`mycroft.skills.train` messages and registrations are serialized. When
`instant_train` is `false`, registrations only mark engines dirty. The first
match request or an explicit train message triggers the actual training pass.

## MarkovIntentEngine

`MarkovIntentEngine` is the per-language matching core and is usable
standalone. Key methods:

- `add_intent(name, samples)`: register an intent (marks the engine dirty).
- `remove_intent(name)`: drop an intent.
- `train()`: build the shared vocabulary and one chain per intent.
- `calc_intents(utterance, blacklisted_intents=None, blacklisted_skills=None)`:
  return `(intent_name, confidence)` pairs sorted by confidence.
- `update_online(intent_name, utterance)`: append a sample and retrain.

See [Quickstart](quickstart.md) for a standalone usage example.

---
[Home](index.md) · [Domain pipeline →](domain_engine.md)
