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

The end-to-end tests skip when `ovoscope` is not installed. `test_markov_e2e.py` also skips
without `ovos-skill-hello-world` and `ovos-skill-naptime`.

## What the workflows check

- `coverage.yml`: fails when a test fails, or when the line coverage of `ovos_markov_pipeline`
  is below 85%.
- `license_check.yml`: fails on a forbidden dependency license.
- `lint.yml`: fails on an error in a workflow file. It reports `ruff.toml` (line length 100) and
  `.pre-commit-config.yaml` findings and does not fail on them.
- `opm-check.yml`: reports whether the classes of the entry points import. It does not fail on an
  import error.
- `pip_audit.yml`: reports known vulnerabilities and does not fail on them.
- `release_workflow.yml`: a merged pull request to `dev` publishes an alpha and changes
  `version.py` and `CHANGELOG.md`. Do not edit the two files by hand. A pull request that changes
  only documentation publishes nothing. Documentation here is a root Markdown file other than the
  changelog, or a Markdown page or an image in `docs/`.

## Rules for changes

- Open pull requests against `dev`.
- A change to a config key, a bus message or an entry point changes the docs tables too.
  `docs/check_examples.py` compares them.
- A registration payload of `ovos.*` names its skill in `data`, not in `context`. The tests in
  `test/unittests/test_pipeline_extra.py` check this.
