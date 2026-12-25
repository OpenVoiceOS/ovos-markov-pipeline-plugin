# Configuration

<!-- agent-hint
covers: the config block, the meaning of each key, how to choose values and stemming languages
source: ovos_markov_pipeline/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: concepts.md, calibration.md
-->

This page helps you choose the values of `intents.ovos-markov-pipeline-plugin` in
`mycroft.conf`. All keys are optional. This block holds the default values:

```json
{
  "intents": {
    "ovos-markov-pipeline-plugin": {
      "order": 2,
      "smoothing": 1e-5,
      "kneser_ney": true,
      "backoff": true,
      "stem": false,
      "char_fallback": false,
      "char_fallback_threshold": 0.05,
      "online_learning": false,
      "instant_train": false,
      "conf_high": 0.75,
      "conf_med": 0.55,
      "conf_low": 0.30,
      "max_words": 50
    }
  }
}
```

## Model keys

| Key | Default | Meaning |
|---|---|---|
| `order` | `2` | Number of words of context. A value below 1 becomes 1. |
| `smoothing` | `1e-5` | Count that the chain adds to each word after a known context. |
| `kneser_ney` | `true` | Uses Kneser-Ney smoothing in place of the `smoothing` count. |
| `backoff` | `true` | Trains chains with a shorter context for unknown contexts. |

A larger `order` needs longer samples. A sample teaches the chain of that order only when it
has more than `order` words. Use `order: 1` when your samples are short.

Set `kneser_ney` to `false`. With `true`, different intents can get the same score
([issue #14](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/14)).

## Thresholds

| Key | Default | Meaning |
|---|---|---|
| `conf_high` | `0.75` | The `-high` stage accepts a confidence above this value. |
| `conf_med` | `0.55` | The `-medium` stage accepts a confidence above this value. |
| `conf_low` | `0.30` | The `-low` stage accepts a confidence above this value. |

Keep `conf_low <= conf_med <= conf_high`. If the order is different, the plugin writes a
warning to the log. The confidence depends on the number of intents, so measure your own set
with [Calibration](calibration.md).

## Match and training keys

| Key | Default | Meaning |
|---|---|---|
| `max_words` | `50` | The plugin skips utterances with more words. |
| `instant_train` | `false` | Trains at each intent registration, from the first one. |
| `online_learning` | `false` | After a match above `conf_high`, adds the utterance to the samples and trains. |
| `char_fallback` | `false` | Trains character chains too. |
| `char_fallback_threshold` | `0.05` | The engine uses the character chains when the two best confidences differ by less. |

The utterances that `online_learning` adds stay in memory only. A restart or another
registration of the intent removes them. A wrong match above `conf_high` also becomes a sample.

## Languages

| Key | Default | Meaning |
|---|---|---|
| `stem` | `false` | Stems samples and utterances with the Snowball stemmer. |

The plugin makes one engine for `lang` and for each entry of `secondary_langs` in
`mycroft.conf`. It selects the engine with the same tag, or else the first engine whose tag
starts with the same language code.

Matching works on words that spaces separate. Stemming is available for these languages:

| Language | Stemming |
|---|---|
| pt-PT | yes |
| pt-BR | yes |
| es-CO | yes |
| fr-FR | yes |
| it-IT | yes |
| de-DE | yes |
| nl-NL | yes |
| da-DK | yes |
| kab | no |
| hi-IN | yes |
| bn-IN | no |
| mwr | no |

The stemmer covers 26 language codes. This command prints all of them:

```bash
sed -n '/_LANGS = {/,/}/p' ovos_markov_pipeline/__init__.py
```

The stemmer needs the `stem` extra. Without the extra, or with a language that has no stemmer,
the plugin runs without stemming and gives no error.

---
[← How it matches](concepts.md) · [Home](index.md) · [Pipeline and bus messages →](pipeline.md)
