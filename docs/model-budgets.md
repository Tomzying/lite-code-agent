# Model capabilities and request budgets

All provider adapters share `model_capabilities()` and the same request-budget
helpers. Roulette and interleaving models use the smallest member limits and the
largest member request estimate, without selecting or querying a model.

Capabilities distinguish the total context window, maximum input and maximum
output. Resolution uses explicit capacity overrides, bundled official snapshot
specifications, then LiteLLM's local model registry. Unknown models use a 64,000
context/input fallback and a conservative output limit. The source is saved in
`context_budget.model_capabilities`; the interactive footer marks fallback limits.
`/model` shows model limits, input budget, generation cap and compaction threshold.

The normal input budget is the minimum of the model input limit and the model
context window minus safety margin and planned output headroom. Planned headroom
is the smaller of `reserve_output_tokens` and the generation limit. Compaction
starts at `compact_at` times this input budget. Each main request caps output by
the configured generation limit, model output limit and actual remaining space.
Summary requests have an independent output reservation and input ceiling.

Use one generation setting:

```yaml
model:
  max_output_tokens: 32768
agent:
  memory:
    enabled: true
```

The old `agent.memory.max_tokens` ceiling is ignored, including when loading old
configurations and sessions, and is omitted from newly saved agent settings.
Working memory's internal `max_tokens` records the resolved model capacity.

Legacy `model.model_kwargs.max_tokens`, `max_completion_tokens` and
`max_output_tokens` remain accepted. Equal duplicate values are compatible;
conflicting values raise a configuration error. Adapters translate the canonical
limit to their own API field. `model.context_window` and `model.max_input_tokens`
can explicitly describe a restricted deployment or an unregistered model.

Service-reported model IDs can tighten known limits, but cannot automatically
expand them. Model switches discard response metadata from different connection
configurations; session restore recalculates budgets rather than trusting saved
derived values. Token counts are estimates, including a provisional per-image
allowance, so keep a safety margin. Provider-reported usage remains authoritative.
