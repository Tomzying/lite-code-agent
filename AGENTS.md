# lite-code-agent overview

- lite-code-agent is a lightweight, extensible, resumable coding agent CLI.
- It is derived from mini-swe-agent; the goal is still the simplest, smallest,
  most readable agent that does the job.

Source layout under `src/litecode_agent/`

```text
protocols.py      Model, Environment and Agent interfaces
agents/           Agent loop, interactive execution and failure tracking
auth/             Credential providers, ChatGPT login and local storage
config/           YAML presets, templates and configuration resolution
environments/     macOS Seatbelt, local, container and remote execution
memory/           Working memory, context budgets and history compaction
models/           Provider adapters, request tracking and message formats
run/              CLI entry points, utilities and benchmark runners
session/          Trajectory storage, discovery and resume settings
terminal/         Full-screen and scrolling interfaces, slash commands
tools/            Tool protocol, registry, file operations and output logs
utils/            Shared logging and serialization helpers
```

- `run/litecode.py` selects the runtime. Fresh sessions use `config/litecode.yaml`
  by default. On `--resume`, explicit config files and CLI flags override saved settings.
- Tool availability depends on the active registry. Keep prompts and history
  compaction consistent with the tools the model can call.
- In CLI config layers, `tools` replaces the active list and `add_tools` extends it.
  Model fallback must respect explicit tool lists, including an empty list.
- Keep direct `!` commands out of model memory and persistent input history.
  Check deadlines between tools and preserve one result for each native call.
- Keep credentials in environment variables or the credential store. Test
  persistence with synthetic values only. Never publish raw session traces.
- For localization experiments, keep raw trials and plans together. Validate
  fingerprints before rescoring. Use a fresh directory for changed execution code.
- Keep local execution sandboxed by default. Unrestricted local execution
  through the CLI requires `--unsafe-local`.
- Run `ruff check src tests` and `pytest -m "not external"` for core checks.
  For noninteractive test runs, set `LITECODE_CONFIGURED=true` as in CI.

- The project embraces polymorphism: Every individual class should be simple, but we offer alternatives
- Every use case should start with a run script, that picks one agent, environment, and model class to run
- Do not introduce LangChain or LangGraph.
- `litecode_agent/__init__.py` re-exports the protocols from
  `litecode_agent/protocols.py`; import from either.

# Style guide

1. Target python 3.10 or higher
2. Use python with type annotations. Use `list` instead of `List`.
3. Use `pathlib` instead of `os.path`. Use `Path.read_text()` over `with ...open()` constructs.
4. Use `typer` to add interfaces
5. Keep code comments to a minimum and only highlight particularly logically challenging things
6. Do not append to the README unless specifically requested
7. Use `jinja` for formatting templates
8. Use `dataclass`/`pydantic` for keeping track of config
9. Do not catch exceptions unless explicitly told to.
10. Write concise, short, minimal code.
11. In most cases, avoid initializing variables just to pass them to a function. Instead just pass the expression to the function directly.
12. Not every exception has to be caught. Exceptions are a good way to show problems to a user.
13. This repository rewards minimal code. Try to be as concise as possible.

Here's an example for rule 11:

```python
# bad
a = func()
Class(a)

# good
Class(func())
```

## Test style

1. Use `pytest`, not `unittest`.
2. <IMPORTANT>Do not mock/patch anything that you're not explicitly asked to do</IMPORTANT>
3. Avoid writing trivial tests. Every test should test for at least one, preferably multiple points of failure
4. Avoid splitting up code in multiple lines like this: `a=func()\n assert a=b`. Instead, just do `assert func() == b`
5. The first argument to `pytest.mark.parametrize` should be a tuple (not a string! not a list!), the second argument must be a list (not a tuple!).

Here's an example for rule 4:

```python
# bad
result = func()
assert result == b

# good
assert func() == b
```

# Commit messages

Use the following format for commit messages:

- `ci: description` for all testing related changes, and changes to github workflows etc.
- `dev: description` for development related changes, including updates to the agent rules
- `fix(component): description` for bug fixes
- `feat(component): description` for new features
- `enh(component): description` for enhancements
- `docs: description` for documentation
- `ref(component): description` for refactoring
- `chore: description` for maintenance tasks (pre-commit hooks, imports, etc.)

Generally, the description should focus on the intent of the changes, not the implementation details.

## Reviewing

While preparing the commit message, flag critical issues that should be addressed before committing. Do not flag style issues or minor changes.

Flag the following:

- Anything that might raise an unhandled exception in an unintentional manner
- Anything that looks logically wrong or inconsistent
- Breaking changes to protocols/interfaces without corresponding updates to implementations

Flag the following style issue as minor:

- Imports not at top of file

## Components

Use these component names in parentheses for `fix`, `feat`, `enh`, and `ref` commits:

- `models` - Changes to model interfaces (litellm, anthropic, openai, portkey, openrouter)
- `agents` - Changes to agent classes (default, interactive, multimodal)
- `env` - Changes to environments (docker, local, singularity, bubblewrap, swerex)
- `tools` - Changes to the tool protocol / registry
- `memory` - Changes to the memory system
- `session` - Changes to session persistence / resume
- `config` - Changes to configuration files or config handling
- `run` - Changes to run scripts (litecode, hello_world)
- `benchmarks` - Changes to benchmark runners (swebench, inspector)
- `cli` - Changes to CLI argument handling
- `deps` - Dependency updates
