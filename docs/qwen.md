# Qwen configuration

Save the key using the hidden input prompt:

```sh
litecode-extra config set DASHSCOPE_API_KEY
```

Start a session with the bundled model overlay:

```sh
litecode -c litecode.yaml -c qwen.yaml
```

Or select the model directly:

```sh
litecode -m dashscope/qwen3-coder-flash
```

To use Qwen as the default for future sessions:

```sh
litecode-extra config set LITECODE_MODEL_NAME dashscope/qwen3-coder-flash
```

The DashScope provider uses `https://dashscope.aliyuncs.com/compatible-mode/v1`
by default. Set `DASHSCOPE_API_BASE` for another region; the API key must belong
to that region. Credentials are stored in the local global configuration,
not in the bundled YAML. Benchmark workers receive the DashScope environment
variables without putting them in task payloads.

Run the fixed Explicit Edit pilot in a new result directory:

```sh
litecode-extra edit-bench --model dashscope/qwen3-coder-flash --output benchmark-results/explicit-edit-24-qwen
```

This runs 24 tasks with each of the two patch tools (48 trials).
