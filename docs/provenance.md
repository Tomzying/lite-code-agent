# Source provenance and project contribution

lite-code-agent derives from mini-swe-agent. It retains its MIT license and
copyright in `LICENSE.md`; this is a derivative project, not an independently
invented implementation of every component.

The local mini-swe-agent checkout used for the 2026-10-15 comparison identifies
itself as version 2.4.6 at revision
`a83fcae82d2a08f0ee0c688f9d137b3566c097f8`. This is a comparison snapshot, **not a
verified historical fork point**: this litecode working directory has no Git
history from which to establish one. The table describes inspected modules and
current responsibilities rather than asserting a line-by-line authorship audit.
The inspected default loop, native tool-call model and version file match that
revision. Other files in the local upstream checkout have uncommitted changes;
they are not treated as a pristine upstream reference for this comparison.

| Capability | Inspected mini-swe-agent baseline | litecode changes |
| --- | --- | --- |
| Agent/Model/Environment layering | Inherited structure and protocols | Retained and extended with tool, history and runtime interfaces |
| Agent loop | Query/action loop, error handling, cost/call/time limits, trajectory saving | Multi-tool execution, direct-answer completion, failure policies and resume |
| Model adapters | Existing provider adapters and native Bash tool calls | Registry tool schemas, shared request runtime, capability budgets and normalized history |
| Editing | Command execution can edit files | Dedicated read/edit/write tools, Codex patch adaptation and unified-diff alternative |
| Working memory | No working-memory module in the inspected snapshot | Structured memory, history compaction and model-derived request budgets |
| Sessions | Trajectory saving already exists | Trajectory loading, runtime restoration, switching, naming and CLI commands |
| Environments | Local/container alternatives | Seatbelt default with fail-closed behavior and workspace boundaries |
| Terminal | Existing interactive agent and utilities | Conversation TUI, status phases, command/model/session selectors and clipboard images |
| Evaluation | Existing benchmark runners/tests | Local multi-harness comparison, fixed Explicit Edit pilot and tool fixtures |

Primary upstream sources:

- [mini-swe-agent snapshot](https://github.com/SWE-agent/mini-swe-agent/tree/a83fcae82d2a08f0ee0c688f9d137b3566c097f8)
- [Inherited loop](https://github.com/SWE-agent/mini-swe-agent/blob/a83fcae82d2a08f0ee0c688f9d137b3566c097f8/src/minisweagent/agents/default.py)
- [Inherited native tool-call model](https://github.com/SWE-agent/mini-swe-agent/blob/a83fcae82d2a08f0ee0c688f9d137b3566c097f8/src/minisweagent/models/litellm_model.py)

The Codex patch implementation is a Python adaptation of a separately pinned
OpenAI source revision. Its Apache-2.0 license, original notices, integration
restrictions and behavior differences are recorded in
[`third_party/codex/NOTICE`](../third_party/codex/NOTICE) and
[patch tools](patch-tools.md). It is not a reproduction of the entire Codex agent.

These additions establish implementation scope, not general performance gains.
Published claims must identify the task protocol, model, tool policy and limits;
consult the [historical evidence and exclusions](benchmarks/evidence.md).
