# 模型与认证解耦改造：需求和验收

## 范围

保留 Agent Loop、工具协议及现有 YAML／轨迹兼容性。新增官方 OpenAI Responses SDK 适配器及 ChatGPT 直接 OAuth 登录，不依赖 Codex 执行引擎。不在本次重写 UI、工具策略或全部历史格式。

## 需求

1. 认证独立于推理适配器：环境变量 API Key 与 ChatGPT OAuth 共用凭据解析入口。初始化、恢复、模型发现不得隐式启动登录。
2. LiteLLM Chat／Responses／文本适配器与新增官方 SDK 的公共请求控制、重试、审计、用量和响应验证流程只维护一份。官方 SDK 不继承 LiteLLM 适配器；SDK 自动重试关闭。其他已有适配器维持原实现，通过可选能力接口逐步接入。
3. 模型显式提供历史兼容声明、运行状态恢复和取消检查设置接口；旧第三方模型保留可选能力回退。
4. 请求审计统一记录用途、状态、耗时、可用 Token 和费用来源；保留旧统计字段及旧轨迹的统计回退。
5. OAuth 使用 PKCE、state、nonce、签名验证、发行方／受众／到期校验；返回账号身份不匹配不得覆盖旧凭据。令牌仅保存在独立用户目录的受保护文件，不进入 YAML、轨迹、模板或日志。跨进程刷新互斥。
6. 登录必须由用户命令触发；支持登录、退出、查看连接状态。OAuth 推理使用官方 Responses endpoint、store=false、stream=true，完整消费终态事件。
7. 模型发现支持环境变量及 OAuth；账号未连接时静默跳过，失败不影响其他服务。切换失败保留原模型及历史。
8. 套餐美元费用为未知，不宣称免费；保留已知费用累计值，另记录完整性。美元预算无法约束未知费用时明确提示，时间／调用限制继续有效。

## 验收

- 本地 HTTP 服务验证真实官方 SDK 请求、工具调用闭环、结构化失败、无终态断流、重试上限及截止时间；不调用付费远程模型。
- 真实签名 JWT 与本地 OAuth 服务验证成功登录、错误 state／nonce／签名／受众／身份、权限缺失、刷新与退出；凭据文件权限和序列化泄漏检查。
- 旧 Chat、Responses、文本模型、会话恢复、跨模型切换、工具及评测相关测试通过。
- 新统一审计包含格式校验失败请求的用量；旧轨迹统计仍可读取。终端和评测显示未知费用语义。
- CLI 帮助、登录入口、配置和使用文档可用。
- 浏览器真实账号授权需要用户操作；没有完成实际授权时，只报告本地协议验证，不能宣称真实套餐推理已通过。

## 官方协议依据

- https://developers.openai.com/siwc/token-sharing-open-source/sign-in
- https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference

## 实施记录

已完成：

- `auth/` 独立管理环境变量凭据、OAuth 注册、身份校验、刷新、注销和受保护存储。
- `models/runtime.py` 提取公共请求流程；`models/responses.py` 共用 Responses 格式；`OpenAIResponseModel` 直接使用官方 SDK。
- `ModelRuntimeControl` 和 `PortableHistoryModel` 声明恢复、取消及历史预校验能力。切换模型前校验目标，选定独立连接时不继承旧账号凭据；会话切换在替换当前运行对象前恢复候选对象。
- `/login`、`/logout`、`/account` 通过入口注入的处理函数工作；命名账号进入模型目录。
- 统一请求记录支持 task／summary／title、失败请求及格式校验失败时的可用用量；评测保留旧轨迹回退。费用未知的请求在发起时就标记费用不完整。
- 提供 `chatgpt.yaml` 和 `docs/chatgpt-login.md`，未修改 README。

验证：完整相关回归集 601 项通过；之后对文本凭据入口、重试上限和费用计数的补充模型／Agent 回归单独验证。新增测试不使用 mock 或 patch，不调用付费模型。修改文件通过 Ruff；CLI 帮助和无 API Key 的 ChatGPT 模式启动已验证。

真实账号补验：用户完成授权后，复现末尾 `response.completed.output=[]`、实际输出位于此前 `response.output_item.done` 的流式响应。已按输出索引收集完成项，末尾快照为空时重建输出；仍要求收到终态事件，不能仅凭完成项执行工具。命名的格式错误或截断现在保留用量并回退到任务名称。真实账号的会话命名和 Hello 回复均通过（2 次请求），另有 23 项相关回归通过。

限制：OpenRouter／Portkey 等其他适配器未迁移公共请求实现；本轮不重写全部 UI 命令、历史存储格式或工具策略。推理等待期间无网络数据时，取消可能等待当前 SDK 读取超时；流事件到达及重试等待阶段会检查取消。
