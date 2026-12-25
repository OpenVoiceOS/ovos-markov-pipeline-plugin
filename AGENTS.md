# ovos-markov-pipeline-plugin

An OVOS intent pipeline plugin. It trains one word-level Markov chain for each intent and
selects the intent with the lowest perplexity.

## Map

| Path | Content |
|---|---|
| `ovos_markov_pipeline/__init__.py` | `MarkovIntentEngine`, `MarkovPipeline`, `DomainMarkovPipeline`, stemmer |
| `ovos_markov_pipeline/domain_engine.py` | `DomainMarkovIntentEngine` |
| `ovos_markov_pipeline/_bracket_expansion.py` | Template expansion |
| `ovos_markov_pipeline/calibration.py` | `evaluate`, `find_optimal_thresholds` |
| `ovos_markov_pipeline/slots.py` | `SlotExtractor`, not used by the pipeline |
| `ovos_markov_pipeline/cache.py` | `IntentCache`, not used by the pipeline |
| `ovos_markov_pipeline/version.py` | Version, written by the release workflow |
| `test/unittests/`, `test/end2end/` | Unit tests, and MiniCroft tests with `ovoscope` |
| `benchmark/` | Comparison with nebulento |
| `examples/` | Standalone scripts. `benchmark_utterance_tags.py` needs a CSV file that is not in the repository |
| `docs/` | User and developer pages, with `check_examples.py` |

## Setup and test

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test              # build-tests.yml
.venv/bin/pytest test/end2end/     # ovoscope.yml, needs ovoscope
python3 docs/check_examples.py     # docs against the code
uvx ruff check .                   # lint.yml
uvx pre-commit run --all-files     # lint.yml
```

The end-to-end tests skip when `ovoscope` or the fixture skills are not installed.

## Rules that workflows enforce

- `coverage.yml`: line coverage of `ovos_markov_pipeline` is at least 85%.
- `lint.yml`: `ruff.toml` (line length 100) and `.pre-commit-config.yaml`.
- `opm-check.yml`: the plugin entry points load and have the pipeline interface.
- `license_check.yml` and `pip_audit.yml`: dependency licenses and known vulnerabilities.
- `release_workflow.yml`: a merged pull request to `dev` publishes an alpha and changes
  `version.py` and `CHANGELOG.md`. Do not edit them by hand.

## Rules for changes

- Open pull requests against `dev`.
- A change to a config key, a bus message or an entry point changes the docs tables too.
  `docs/check_examples.py` compares them.
- A registration payload of `ovos.*` names its skill in `data`, not in `context`. The tests in
  `test/unittests/test_pipeline_extra.py` check this.
