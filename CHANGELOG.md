# Changelog

## Unreleased

- Restrict root pytest collection to project tests; classify optional execution
  backend tests so core CI can run without pulling container images.
- Replace the stale mocked CLI-save test with deterministic CLI/tool/save coverage
  for both default and interactive agents.
- Add Linux/macOS CI for installation, lint, tests, coverage reports and builds.
- Move `datasets` to the `benchmarks` extra; retain it in development/full extras,
  load it on demand and explain how to install it when SWE-bench needs it.
- Isolate generated trees from searches and source distributions.
- Exclude Python caches from wheel package data while retaining configuration,
  terminal styles and third-party licenses; smoke-test installed wheels in CI.
- Document inherited contributions, platform validation and historical benchmark
  exclusions; retain original licenses and raw local experiment records.

No release tag or historical release date is assigned to these working-tree changes.
