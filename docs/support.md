# Support and validation boundaries

Python 3.10+ is required. Linux and macOS are target platforms for the agent core;
the default safe local CLI path requires macOS `/usr/bin/sandbox-exec`. Failure to
start Seatbelt stops execution; there is no automatic unrestricted fallback.
Linux users must select a suitable execution backend. Windows is not a validated
target. Package classifiers describe target platforms, not a claim that every
default configuration works on both.

| Area | Available evidence | Not established by that evidence |
| --- | --- | --- |
| Deterministic model + local environment | Real CLI execution, tool write, saved trajectory and loadable runtime configuration | Provider reliability or safe execution of untrusted tasks |
| Official OpenAI Responses adapter | Local HTTP ChatGPT/API-key protocol tests, completion events, output limits, history and runtime restore | Every account/model/proxy combination |
| LiteLLM, OpenRouter, Portkey, Requesty | Adapter tests, shared capability/output-budget tests, selected local HTTP integration | All live suppliers and deployment profiles |
| Roulette/interleaving | Conservative composite budget tests | Every wrapped agent/model protocol combination |
| macOS Seatbelt | Native sandbox and tool tests on macOS | Equivalent behavior on Linux or Windows |
| Docker/Podman, SWE-ReX | Optional tests when a working backend is present | Validation on this machine when those tests skip |
| Bubblewrap, Singularity | Optional backend tests | Validation without those tools or a compatible host configuration |
| Modal, Contree | Optional implementations/dependencies | A verified production deployment or a complete live test matrix |
| Session portability | Versioned litecode format, restore and message-format tests | Arbitrary upstream/third-party trajectories or arbitrary cross-provider history |

The normal test run gates paid API tests behind `--run-fire`; it does not silently
spend money when a credential happens to exist. Run those tests only with explicit
human authorization and inspect each provider's configuration first.

On the audit host, before the publication fixes, the suite reported 931 passed,
76 skipped and one stale CLI-fixture failure. Skips were 36 Docker/Podman, 15
Bubblewrap, 12 Singularity, three Programbench and ten live-provider credential
checks. These counts describe that host and revision, not permanent coverage.
Current CI publishes its own JUnit and coverage reports. A green core job excludes
`external` tests and must not be described as successful container validation.

To add a supported combination, record the Python/OS, adapter and provider auth
mode, execution backend, exact model identifier and source revision. Verify at
least a direct response, a real tool round trip, save/resume, bounded requests and
failure handling. Keep credentials and private request bodies out of the record.
