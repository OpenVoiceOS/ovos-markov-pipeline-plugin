# ovos-markov-pipeline-plugin

<!-- agent-hint
covers: what the plugin does, install, mycroft.conf, config keys, one Python example, limits
source: ovos_markov_pipeline/__init__.py, pyproject.toml, test/unittests/test_engine.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) intent pipeline plugin finds the intent of an
utterance with Markov chains. It trains one word-level chain for each intent from the example
sentences of the intent. The intent whose chain gives the utterance the lowest perplexity wins.
Skills register intents on the message bus, with the same messages that they send to other
template engines.

## Install

```bash
uv pip install --prerelease=allow ovos-markov-pipeline-plugin
```

The package has prereleases only, so the command allows prereleases.

For stemming, install the `stem` extra:

```bash
uv pip install --prerelease=allow "ovos-markov-pipeline-plugin[stem]"
```

Run the command in the environment that runs OpenVoiceOS, and restart OpenVoiceOS.

## Configuration

Add the three stages of the plugin to `intents.pipeline` in `mycroft.conf`. Your list replaces
the default list, so keep the other stages that you use.

```json
{
  "intents": {
    "pipeline": [
      "ovos-stop-pipeline-plugin-high",
      "ovos-converse-pipeline-plugin",
      "ovos-markov-pipeline-plugin-high",
      "ovos-fallback-pipeline-plugin-high",
      "ovos-markov-pipeline-plugin-medium",
      "ovos-fallback-pipeline-plugin-medium",
      "ovos-markov-pipeline-plugin-low",
      "ovos-fallback-pipeline-plugin-low"
    ],
    "ovos-markov-pipeline-plugin": {
      "kneser_ney": false
    }
  }
}
```

The block sets `kneser_ney` to `false` because of
[issue #14](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/14): with the
default value `true`, different intents can get the same score.

All keys are optional.

| Key | Default | Effect |
|---|---|---|
| `order` | `2` | Number of words of context. The minimum is 1. |
| `smoothing` | `1e-5` | Count that the chain adds to each word after a known context, when `kneser_ney` is `false`. |
| `kneser_ney` | `true` | Uses Kneser-Ney smoothing. |
| `backoff` | `true` | Uses shorter contexts when a context is unknown. |
| `stem` | `false` | Stems samples and utterances. Needs the `stem` extra. |
| `char_fallback` | `false` | Adds a character-level score when the two best intents are close. |
| `char_fallback_threshold` | `0.05` | The largest difference that counts as close. |
| `online_learning` | `false` | Adds an utterance to the samples after a match above `conf_high`. |
| `instant_train` | `false` | Trains at each intent registration. |
| `conf_high` | `0.75` | Threshold of the `-high` stage. |
| `conf_med` | `0.55` | Threshold of the `-medium` stage. |
| `conf_low` | `0.30` | Threshold of the `-low` stage. |
| `max_words` | `50` | The plugin skips utterances with more words. |

A second entry point, `ovos-markov-domain-pipeline-plugin`, selects a skill first and then an
intent of that skill. Read [Domain pipeline](docs/domain_engine.md) before you use it.

## Example

The matching engine also works from Python, without a message bus.

```python
from ovos_markov_pipeline import MarkovIntentEngine

engine = MarkovIntentEngine(order=1, kneser_ney=False, backoff=False)
engine.add_intent("weather:get_weather", [
    "what is the weather", "what is the weather like",
    "how is the weather today", "tell me the weather",
    "what is the forecast", "is it going to rain",
    "will it rain today", "what is the temperature",
])
engine.add_intent("timer:set_timer", [
    "set a timer for five minutes", "set a timer for ten minutes",
    "start a timer", "set a countdown",
    "timer for five minutes", "remind me in ten minutes",
    "start a countdown", "set an alarm for five minutes",
])
engine.add_intent("music:play_music", [
    "play some music", "play jazz music",
    "play rock and roll", "put on some music",
    "play my playlist", "play something relaxing",
    "i want to listen to music", "play the radio",
])
engine.train()

print(engine.calc_intents("what is the weather today")[0][0])      # weather:get_weather
print(engine.calc_intents("set a timer for three minutes")[0][0])  # timer:set_timer
print(engine.calc_intents("play my playlist")[0][0])               # music:play_music
```

`calc_intents` returns `(intent_name, confidence)` pairs, highest confidence first. The
training also prints one line for each chain.

## Limits

- A match from the plugin holds the utterance and the confidence, with no slot values. In OVOS,
  an intent transformer such as `ovos-keyword-template-matcher` can add them after the match.
- A transformer does not help an intent that declares `required_slots`. `ovos-core` ignores the
  match unless the session context fills each required slot.
- With `char_fallback: false`, an utterance needs more than `order` words for a score that
  depends on the words.
- Confidence compares the registered intents with each other. With one intent, each utterance
  that has at least `order` words gets confidence 1.0.
- After the plugin removes an intent, it matches nothing until the next training.
- A disable from one session disables the intent for all sessions
  ([issue #20](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/20)).

## Documentation

| Page | What you get there |
|---|---|
| [How it matches](docs/concepts.md) | What a chain learns and how a score becomes a confidence. |
| [Configuration](docs/configuration.md) | How to choose values, and which languages have stemming. |
| [Pipeline and bus messages](docs/pipeline.md) | Match rules, training and bus messages. |
| [Domain pipeline](docs/domain_engine.md) | The variant that selects a skill first. |
| [Calibration](docs/calibration.md) | How to measure accuracy with labelled data. |
| [Slot extraction](docs/entities.md) | The `SlotExtractor` class. |
| [Model files](docs/caching.md) | The `IntentCache` class. |
| [Benchmark](docs/benchmark.md) | How to compare the engine with a fuzzy matcher. |
| [Troubleshooting](docs/troubleshooting.md) | Causes of a missing or wrong match. |
| [OpenVoiceOS technical manual: intent pipeline](https://openvoiceos.github.io/beta-technical-manual/pipelines-overview/) | Where this plugin sits among the OVOS pipeline plugins. |

## License

Apache-2.0
