# Codex proxy and model selection

Save the key through hidden input:

```sh
litecode-extra config set OPENAI_PROXY_API_KEY
```

Start with the supplied profile:

```sh
litecode -c litecode.yaml -c openai_proxy.yaml
```

This profile uses `openai/gpt-6.1-sol`, the Responses adapter, and
`https://api.claudecode.net.cn/api/codex/v1`. The site's generic `/v1/models`
list includes names that are unavailable through this key's Codex route.
Discovery therefore queries `/api/codex/v1/models`.

Use `/model` to open the model picker. Up/Down and Ctrl+P/Ctrl+N move the
selection; Enter confirms and Escape cancels. The fullscreen picker also
filters models as you type. `/model provider/model` and configured aliases
remain supported. Selection sends no model request and preserves the current
conversation. Cancellation returns to the task prompt.

The picker combines the current model, explicit `agent.model_options`, and
model lists from configured services with credentials present. Service routes
are in `model_catalogs.yaml`; override them with `agent.model_catalogs`, or set
that field to `{}` to disable network discovery. A failed service produces a
notice while the remaining lists are still available.

Each discovered entry carries its own adapter, base URL and environment-variable
name. Keys are resolved only when sending a request and are not serialized in
the model profile. Chat/Responses switches translate portable message and tool
result items at the request boundary; original history stays intact. Opaque
Responses reasoning items are omitted when preparing a Chat request.

Run the fixed pilot with the same profile:

```sh
litecode-extra edit-bench --model-config src/litecode_agent/config/openai_proxy.yaml --output benchmark-results/explicit-edit-24-codex-proxy
```

This is a local 24-task, two-tool experiment. Model names and usage are reported
by the proxy; LiteLLM cost estimates do not establish the proxy's billed price.
