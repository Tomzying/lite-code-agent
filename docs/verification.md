# Local publication-change verification

Measured on 2026-10-15 with CPython 3.11.15, macOS arm64. These are local checks,
not a hosted Linux/macOS CI result or a paid-provider reliability evaluation.

| Check | Result |
| --- | --- |
| Root `pytest --collect-only -q` | 1,013 project tests, no collection errors |
| Root full suite with coverage | 935 passed, 78 skipped, zero failures/errors; 188.58 seconds |
| Statement coverage | 84% rounded; 7,340 statements, 1,171 missed |
| Ruff over `src tests` | Passed |
| Fresh base environment without `datasets` | Both SWE-bench help and missing-dependency checks passed (four tests) |
| Built wheel installed into that base environment | Imports from wheel site-packages; CLI help available |
| CLI execution from installed wheel without `datasets` | Default and interactive Agent tool/write/save tests both passed |
| Wheel and source archive | Configuration, inspector styles and Codex notices retained; raw experiment/download trees and Python caches excluded |
| Isolated PEP 517 build | Source archive and wheel both built successfully, including building the wheel from the source archive |

The 78 skips consist of the audit's 76 missing-backend/credential tests plus two
checks that intentionally require an installation without `datasets`. Those two
checks passed in the separate base environment. See [support boundaries](support.md)
for the original skip categories and [development commands](../CONTRIBUTING.md)
to reproduce the checks.

No full external backend or live provider validation is implied. CI will produce
its own coverage/JUnit results after the repository is published. Its core jobs
exclude tests marked `external`, use local model-cost metadata to avoid a network
dependency during imports, and do not enable paid API tests.
