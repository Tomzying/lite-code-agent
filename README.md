# lite-code-agent

轻量级、可扩展、默认沙箱隔离且支持会话恢复的终端 Coding Agent CLI。

基于 [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 的简洁分层演进，面向真实本地代码编辑与调试场景构建：**协议解耦的多模型运行时**、**Fail-Closed 安全沙箱**、**三级上下文管理**、**只读 Subagent 并行探索**、**跨文件 `apply_patch` 补丁引擎**与 **Textual 全屏 TUI**。

## 运行预览

**全屏 TUI 交互与实时状态栏**（展示当前模型、工作区路径、上下文预算占用与 Seatbelt 沙箱隔离状态）：

![LiteCode TUI 主界面](docs/assets/tui-main.jpg)

**交互式斜杠命令面板**（支持会话清空/恢复、模型切换、账号登录与快捷键提示）：

![LiteCode TUI 斜杠命令](docs/assets/tui-slash-commands.jpg)

---

## 核心架构与工程特性

### 1. 协议解耦、失败降噪与断点续传
- **核心协议解耦**：基于 `Agent` / `Model` / `Environment` / `ToolRegistry` 协议解耦主循环与多模型运行时（[`protocols.py`](src/litecode_agent/protocols.py)、[`runtime.py`](src/litecode_agent/models/runtime.py)、[`registry.py`](src/litecode_agent/tools/registry.py)），同时兼容 **OpenAI Chat Completions** 与 **Responses API**，支持跨协议历史消息双向转换（[`message_formats.py`](src/litecode_agent/models/utils/message_formats.py)）。
- **执行失败指纹与历史报错降噪**：对工具失败按类别（权限拒绝、缺失依赖/命令、超时、测试失败、补丁失败）与操作参数计算指纹（[`execution_failures.py`](src/litecode_agent/agents/execution_failures.py)）；在上下文视图中自动折叠陈旧或已解决的历史诊断，并在阻塞性错误连续触发阈值时自动熔断死循环。
- **原子化轨迹落盘与 `--resume` 恢复**：轨迹文件通过同目录临时文件 + 原子 `replace` 落盘（[`session/__init__.py`](src/litecode_agent/session/__init__.py)）；中断恢复时自动补齐未闭合的 tool call 观测结果并还原工作记忆与统计状态。

### 2. 默认启用的 macOS Seatbelt Fail-Closed 安全沙箱
- **默认拒绝、绝不静默降级**：默认配置 `litecode.yaml` 启用 macOS `sandbox-exec`（[`sandbox.py`](src/litecode_agent/environments/sandbox.py)），同时支持 Docker / Singularity / Bubblewrap 等容器与隔离后端。非 macOS、缺少 `sandbox-exec` 或启动探针自检失败时直接报错中止，**绝不静默退回裸机执行**（裸机运行须显式指定 `--unsafe-local`）。
- **最小权限与敏感边界封锁**：默认禁网，仅放行工作区与临时目录写权限；保护 `.git`、`.agents` 和 `.codex` 等目录免受写入，限制工作区根目录的 `.env`、`~/.ssh`、`~/.aws` 与 `/Library/Keychains` 的读写，并净化 `DYLD_INSERT_LIBRARIES`、`LD_PRELOAD`、`BASH_ENV`、`PYTHONPATH` 等注入环境变量。

### 3. 三级上下文管理体系
- **L1 长输出旁路落盘**：超长工具输出自动落盘到宿主机 `OutputStore`（[`output_store.py`](src/litecode_agent/tools/output_store.py)），默认在上下文中保留截断后的内容。启用工作记忆且模型可调用 [`read_output`](src/litecode_agent/tools/read_output.py) 时，旧轮次中可回查的非失败输出会折叠为 `output_id`，供模型分页读取。
- **L2 结构化工作记忆**：`WorkingMemory`（[`working.py`](src/litecode_agent/memory/working.py)）自动追踪搜索发现、文件改动、测试结果与执行阻塞记录，并以只读数据块注入上下文。
- **L3 预算驱动增量压缩**：结合模型上下文窗口动态推导输入/输出 Token 预算（[`budget.py`](src/litecode_agent/models/utils/budget.py)），在完整交互轮边界执行带预算校验与失败指纹防重机制的增量摘要（[`default.py`](src/litecode_agent/agents/default.py)）。

### 4. 只读 Subagent 与代码定位评测
- **并发只读探索与上下文隔离**：[`explore_codebase`](src/litecode_agent/agents/subagent.py) 支持在 macOS Seatbelt 禁写边界下并行委派最多 3 个只读子任务（仅开放 `search_code` 与 `read_file`，禁止递归），各子任务独立维护上下文并共享父任务调用预算，主会话按原顺序接收摘要与经过路径/行号校验的结构化证据。
- **SWE-bench Verified 10 仓库 30 题三组对照（90 轮）**：使用 `gpt-6-luna`（`reasoning=low`）分层评测（单文件 / 同目录多文件 / 跨目录多文件各 10 题），完整实验设计、调用开销与逐题明细见 [`docs/benchmarks/localization.md`](docs/benchmarks/localization.md)：

| 组别 | 全量 Hit@1 (30 题) | 跨目录 Hit@1 (10 题) | Recall@5 | 平均耗时 | 主会话峰值 Token |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 单 Agent | 73.3% (22/30) | 70.0% (7/10) | 75.8% | 37.5s | 6,334 *(29/30)* |
| B 串行 Subagent (`max_workers=1`) | **80.0%** (24/30) | **90.0%** (9/10) | 73.6% | 87.7s | 5,808 |
| **C 并行 Subagent (`max_workers=3`)** | **80.0%** (24/30) | **90.0%** (9/10) | **79.4%** | **45.5s** (**-48.1%** vs B) | **5,552** (**-12.3%** vs A) |

### 5. `apply_patch` 补丁引擎与 Explicit Edit 对照评测
- **跨文件批处理与四级渐进匹配**：[`codex_patch.py`](src/litecode_agent/tools/codex_patch.py) 支持单次调用跨文件增/删/改/移与多区块更新，内置四级上下文匹配（精确 → 去尾空白 → 去首尾空白 → Unicode 标点/空白归一化），并在修改时逐字节保留原文件 CRLF/LF 行尾与末尾换行符状态。
- **分层抽样单工具对照评测**：在 Explicit Edit Benchmark 分层抽样 **48 题 × 3 次（144 轮逐字节判定）** 单工具对照中，`apply_patch` 相对 `edit_file` 表现如下（详见 [`docs/benchmarks/apply-patch-edit-stratified-48x3.md`](docs/benchmarks/apply-patch-edit-stratified-48x3.md)）：

| 指标 | `apply_patch` | `edit_file` | 变化 |
| --- | ---: | ---: | ---: |
| 最终逐字节通过率（144 轮） | **133 / 144 (92.4%)** | 131 / 144 (91.0%) | +1.4 pp |
| **首轮编辑通过率（全部轮次）** | **122 / 144 (84.7%)** | 104 / 144 (72.2%) | **+12.5 pp** |
| **编辑工具调用总次数** | **170**（1.18 次/轮） | 426（2.96 次/轮） | **-60.1%** |
| **编辑工具失败总次数** | **14** | 53 | **-73.6%** |

---

## 安装与快速开始

需要 Python 3.10+。在本仓库根目录安装：

```bash
python -m pip install -e .
# 开发与测试环境：
python -m pip install -e '.[dev]'
litecode --help
```

在 **macOS** 的具体项目目录中运行（不要在 `/` 或用户主目录 `~` 运行）：

```bash
litecode-extra config setup             # 首次使用：配置模型名（带 provider 前缀）与 API Key
litecode -t "fix the failing test in tests/test_foo.py"
litecode                                # 进入全屏 TUI 交互模式
```

全局配置保存在系统用户配置目录 `lite-code-agent/.env`，可用 `LITECODE_GLOBAL_CONFIG_DIR` 覆盖。也支持直接通过环境变量提供 API Key，并用 `-m/--model` 临时切换模型。

### ChatGPT 账号登录方式

```bash
litecode-extra auth login
litecode -c litecode.yaml -c chatgpt.yaml
# 保留 GPT 补丁工具并启用只读探索
litecode -c litecode.yaml -c chatgpt.yaml -c subagent.yaml -m gpt-6-luna
litecode-extra auth status
```

用 `/status` 查看工具和预算，`/usage` 查看用量，`/diff` 或 `/diff --staged` 查看工作区差异（包含会话前的改动）。全屏模式下输入 `@路径` 后按 Tab 补全，双击 Esc 暂停，运行中按 Ctrl+C 停止，`/quit` 退出。手动 `!` 命令不进入模型工作记忆，已执行的文件改动仍然保留。

`tools` 替换已有工具列表，`add_tools` 按配置顺序追加。通用配置使用 `edit_file`，显式叠加 `chatgpt.yaml` 或 `openai_proxy.yaml` 可启用 `apply_patch`。请通过 `api_key_env` 引用密钥。轨迹保存会过滤常见凭证配置字段，但对话、附件和工具输出仍可能包含个人数据，请勿直接公开原始轨迹。

---

## 配置、会话与安全说明

- **配置叠加**：默认加载内置 `litecode.yaml`。一旦显式使用 `-c/--config`，需将 `litecode.yaml` 一并写出：
  ```bash
  litecode -c litecode.yaml -c model.model_kwargs.temperature=0.5 -t "explain this project"
  ```
- **会话恢复**：轨迹默认保存在全局配置目录的 `sessions/` 中，可用 `-o/--output` 指定输出路径，`--resume` 支持断点恢复（仅支持 `lite-code-agent-1` 格式）：
  ```bash
  litecode --resume /path/to/session.traj.json
  # 也可以直接指定下一项任务
  litecode --resume /path/to/session.traj.json -t "next task"
  ```
- **安全边界**：本地 Seatbelt 沙箱保护工作区文件与本机凭据，但不拦截模型 API 请求本身；运行前请确认工作目录、权限与 `--cost-limit` 预算限制。仅在明确接受风险时使用 `--unsafe-local`。
- **滚动终端模式**：可使用 `litecode --no-tui` 关闭全屏 UI。

---

## 命令与目录结构

| 命令 | 用途 |
| --- | --- |
| `litecode`（别名 `lite-code-agent`） | 启动 Coding Agent |
| `litecode-extra`（别名 `litecode-e`） | 配置管理、账号认证、轨迹检查与评测入口 |

```text
src/litecode_agent/
├── protocols.py       # Agent / Model / Environment / Runtime 协议定义
├── agents/            # 主循环控制流、交互式 Agent 与执行失败降噪
├── models/            # LiteLLM / OpenAI Responses / Chat 适配、预算估算与历史转换
├── environments/      # macOS Seatbelt Fail-Closed 沙箱、Docker / Local 等执行环境
├── tools/             # ToolRegistry、apply_patch、edit_file、OutputStore、read_output 等工具
├── memory/            # WorkingMemory 与预算驱动增量压缩
├── session/           # 原子化轨迹落盘与 --resume 会话恢复
├── terminal/          # Textual 全屏 TUI 与斜杠命令面板
└── run/               # CLI 入口与代码定位、Explicit Edit、SWE-bench 评测脚本
```

## 致谢与许可

- 本项目衍生自 Kilian Lieret 与 Carlos E. Jimenez 的 [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)，采用 MIT 许可，详见 [`LICENSE.md`](LICENSE.md)。
- `apply_patch` 补丁解析与匹配引擎参考移植自 Apache-2.0 许可的 OpenAI Codex `apply-patch`，上游声明详见 [`third_party/codex/NOTICE`](third_party/codex/NOTICE)。
