# Benchmark

<!-- agent-hint
covers: how to run the comparison script and what it measures
source: benchmark/compare.py, benchmark/dataset.py
generated: no
verify: python3 docs/check_examples.py
see: calibration.md
-->

This page shows how to measure the accuracy and the speed of the engine against the fuzzy
matcher [nebulento](https://github.com/OpenVoiceOS/nebulento) on your machine. The script and
its dataset follow the nebulento benchmark.

## Data

`benchmark/dataset.py` holds 22 intents, 244 utterances that must match and 24 utterances
that must match nothing. Most test utterances are natural phrases and not copies of the
templates.

## Run it

Run these commands at the root of a clone:

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[benchmark]"
.venv/bin/python -m benchmark.compare
```

The script prints the results and writes no file. Without nebulento, it runs only the Markov
rows.

## Rows

| Row | Settings |
|---|---|
| nebulento token-set-ratio | Fuzzy matcher, for comparison. |
| markov order=1 | `order=1`, `kneser_ney=True`, `backoff=True` |
| markov order=2 (default) | `order=2`, `kneser_ney=True`, `backoff=True` |
| markov order=2 char_fallback | `order=2`, `kneser_ney=True`, `backoff=True`, `char_fallback=True` |

All Markov rows use Kneser-Ney smoothing, so
[issue #14](https://github.com/OpenVoiceOS/ovos-markov-pipeline-plugin/issues/14) affects their
results.

## Measures

| Measure | Meaning |
|---|---|
| Argmax recall | Part of the match cases whose first intent is correct, with no threshold. |
| AUC | How well the confidence separates correct first answers from all other cases. |
| F1 @0.5 | F1 score when a confidence below 0.5 counts as no match. |
| F1 @best | The best F1 score over thresholds from 0.00 to 1.00. |
| Latency | Time of one query: median, 95th percentile and maximum. |

---
[← Model files](caching.md) · [Home](index.md) · [Troubleshooting →](troubleshooting.md)
