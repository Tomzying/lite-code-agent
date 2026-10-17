# ChatGPT 登录与官方 OpenAI SDK

## 使用

先安装当前项目的依赖，再显式登录：

```bash
pip install -e .
litecode-extra auth login
litecode -c litecode.yaml -c chatgpt.yaml
```

浏览器完成登录和套餐授权后返回终端。可用模型取决于账号权限，使用 `/model` 刷新并选择；配置中的模型只是初始值。

交互命令：

- `/login [profile]`：连接账号；不同账号使用不同 profile。
- `/account [profile]`：查看连接状态和已保存的 profile。
- `/logout [profile]`：尝试撤销远程会话，然后清除本地令牌，保留注册映射。
- `/model`：选择模型。已连接的其他 profile 显示为 `chatgpt:profile/模型`。

不写 profile 时，交互命令使用当前模型的账号，否则使用 `default`。独立 CLI 也支持 `litecode-extra auth login|status|logout [profile]`。指定命名账号时，把 YAML 中的 `model.auth.profile` 改成对应名字。

登录不会自动切换当前模型，也不会把命令发送给模型。模型初始化、恢复和模型发现不会自动打开浏览器。浏览器回调使用临时的 `127.0.0.1` 端口，登录等待最多 180 秒。

## 官方 SDK 使用 API Key

同一个 `openai_response` 适配器也支持普通 API Key：

```yaml
model:
  model_class: openai_response
  model_name: gpt-6-sol
  auth:
    type: api_key
    api_key_env: OPENAI_API_KEY
  max_output_tokens: 32768
```

`base_url` 是适配器的连接字段，不能放入 `model_kwargs`。ChatGPT OAuth 仅允许官方 API 地址。API Key 可以配置其他兼容地址。旧 LiteLLM 配置和 `api_key_env` 仍支持。

## 运行与统计语义

官方 SDK 只负责模型请求；提示词、工具、循环、压缩和会话继续由 litecode 管理。ChatGPT 套餐请求强制 `stream=true`、`store=false`，等待终态后才解析工具。无终态断流和失败事件不会被当作完成；输出截断沿用现有恢复流程。无服务器存储时请求加密 reasoning，以支持后续无状态请求。

SDK 自动重试关闭，公共请求层统一处理重试、截止时间和审计。请求记录按 task／summary／title 区分用途，格式不合格的响应仍记录其用量。评测优先读取统一记录，旧轨迹保留原有提取方式。

套餐费用显示为未知，不把 API 单价当成套餐扣费。API Key 接入也默认未知；可以设置 `input_price_per_million` 和 `output_price_per_million` 获取按配置单价计算的估算值，不能视为账单实扣。`instance_cost` 为兼容保留的已知费用累计，`cost_complete=false` 和 `cost_usd=null` 表示总费用未知。美元预算只限制已知部分；请配合调用次数和时间限制使用。

凭据保存在用户配置目录的 `auth/` 下，目录权限 0700、凭据文件 0600，原子写入并对刷新加跨进程锁。会话只保存账号引用。注销远程确认失败时仍清除本地令牌并提示到 ChatGPT 设置撤销访问。

真实登录和套餐调用需要用户在浏览器授权；本地协议测试不能代替账号资格和真实服务验证。

协议依据：[注册与登录](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)、[模型与推理](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)、[账号与刷新](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)。
