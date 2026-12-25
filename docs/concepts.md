# How it matches

<!-- agent-hint
covers: text normalization, training of the chains, perplexity, confidence and the limits of the scores
source: ovos_markov_pipeline/__init__.py, ovos_markov_pipeline/_bracket_expansion.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, pipeline.md
-->

This page tells you why the plugin selects one intent and not another. The
[README example](../README.md#example) shows the engine at work.

## Samples

An intent has a list of sample sentences. A sample can use the OVOS template syntax. The engine
expands each template before the training:

| Template | Samples |
|---|---|
| `(hi\|hello) friend` | `hi friend`, `hello friend` |
| `hello [there] friend` | `hello friend`, `hello there friend` |

A `{slot}` stays in the sample as a literal word. An utterance does not contain that word.

## Text normalization

The engine changes samples and utterances in the same way:

1. It changes the text to lower case and removes spaces at both ends.
2. It collapses each run of spaces into one space.
3. It removes ASCII punctuation from the end of the text.
4. It stems each word, when stemming is on.
5. It splits the text into words.

## Chains

Each intent has one `MarkovChain` from [`markovonnx`](https://pypi.org/project/markovonnx/).
All chains of one engine share one vocabulary. A chain counts which word comes after each
group of `order` words in the samples of its intent. The chain adds no start mark and no end
mark, so a sample of `order` words or fewer adds no count to that chain. With `order: 2`, the
sample `play {song}` adds no two-word context. With `backoff: true`, the chains with a
shorter context can learn from it.

To score an utterance, the chain gives a probability to each word after the first `order` words:

- After a known context, the probability comes from the counts and the smoothing.
- After an unknown context, with `backoff: true`, the chain tries a shorter context.
- If no context is known, each word of the vocabulary has the same probability.

Perplexity is the exponential of the mean negative log probability. A low value means that the
utterance looks like the samples.

## Confidence

The engine turns the perplexity `p` of each intent into a confidence:

```text
confidence(intent) = p(intent)^-3 / sum of p^-3 over all intents
```

This is a softmax over `-log(p)` with a temperature factor of 3. The confidences of all
intents sum to 1.

## Character-level score

With `char_fallback: true`, each intent also has a chain over characters, with an order of 3.
The engine uses it when the two best confidences differ by less than
`char_fallback_threshold`. The result is 60% of the word confidence plus 40% of the character
confidence.

## What the scores cannot do

These statements are for `char_fallback: false`.

- An utterance with fewer than `order` words gets no score.
- An utterance with exactly `order` words has no word to predict. Each intent then gets the
  same confidence, and the first registered intent comes first.
- An utterance that holds only unknown words also gives each intent the same confidence.
- With one intent, the confidence is 1.0 for each utterance that has at least `order` words.
- With many intents, a close result divides the confidence, so a correct intent can stay below
  a threshold.
- With `kneser_ney: true`, different intents can get the same score
  ([issue #14](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/14)).

---
[Home](index.md) · [Configuration →](configuration.md)
