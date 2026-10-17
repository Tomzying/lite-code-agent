# Development and verification

Use Python 3.10 or later. The agent core can use different model and execution
adapters; the default CLI execution environment requires macOS Seatbelt. See
[supported and tested configurations](docs/support.md) and
[upstream attribution](docs/provenance.md).

```sh
python -m pip install -e '.[dev]'
python -m ruff check src tests
python -m pytest -ra
```

Running `pytest` from the root collects only `tests/`. Downloaded repositories,
benchmark results, build outputs and virtual environments are excluded. `.ignore`
also excludes generated trees from ripgrep searches outside a Git checkout.

The default suite does not enable paid model calls. Tests requiring missing tools,
packages or credentials report explicit skips. The `external` marker selects tests
requiring optional container/isolation backends; transitive container fixtures are
marked too. It does not include the platform-native macOS Seatbelt tests.

```sh
# CI-sized checks, including local HTTP model servers and native platform tests
python -m pytest -m 'not external' -ra
# Optional environment checks, on a host prepared for those backends
python -m pytest -m external -ra
# Local coverage report; skipped adapters are not thereby verified
python -m pytest --cov=litecode_agent --cov-report=term-missing -ra
```

CI checks a base installation before installing development dependencies, then
runs lint, tests, coverage reporting and package builds on Linux/Python 3.10 and
macOS/Python 3.12. CI configuration is not evidence of a successful hosted run;
inspect the first run after publishing. External environment tests are excluded
from these jobs. No coverage threshold is invented before a measured baseline.

## Optional dependencies

```sh
python -m pip install -e .                 # CLI, TUI and standard model adapters
python -m pip install -e '.[benchmarks]'    # adds datasets for SWE-bench
python -m pip install -e '.[dev]'           # test tools and benchmark dependencies
python -m pip install -e '.[full]'          # development and optional cloud adapters
```

The `datasets` dependency is loaded only when SWE-bench needs to load data. Help
and normal CLI commands work without it. SWE-bench reports the installation
command when it is absent. Existing development and full installations retain it.
OpenAI, LiteLLM and TUI dependencies remain in the base installation because the
default CLI uses them; splitting them requires a separate compatibility change.

## Publishing

Keep raw results in `benchmark-results/` and downloaded sources in `downloads/`.
They remain available locally and are excluded from source distributions. Curated
historical metadata lives in [benchmark evidence](docs/benchmarks/evidence.md).
Do not attach raw trajectories, credentials, global auth stores or private tasks
to issues or releases. Review any representative trajectory before sharing it.

Build distributable packages with `python -m build` after installing `build`.
`MANIFEST.in` excludes generated/experimental trees while retaining documentation,
tests and third-party license notices. Check the built archives before release.

No repository URL or release tag is fabricated: configure the actual source and
issue URLs when the repository exists, and tag only a verified source revision.
The current directory has no original Git history, so it cannot reconstruct a
historical fork point or commit sequence. Start recording changes from a reviewed
snapshot rather than representing reconstructed history as original history.

## Acceptance checks for these changes

- Root collection contains only project tests; the full available suite has no failures.
- Base installation starts normal/help commands without `datasets`; missing SWE-bench
  dependencies produce an actionable error. Development/full extras still include it.
- Both agent classes execute a tool and save a loadable trajectory through the CLI.
- Wheel/sdist retain configuration and licenses and exclude raw experiment/download trees.
- Hosted CI reports lint, tests and coverage; local checks do not substitute for a hosted run.
- Historical results retain their provenance and explicitly identify invalid/incomplete runs.
