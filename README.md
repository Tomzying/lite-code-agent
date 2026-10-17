# lite-code-agent

轻量级、可扩展、支持会话恢复的 Coding Agent CLI。基于 [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 演进；保留 Agent / Model / Environment 分层，同时加入显式工具、工作记忆和终端交互。功能已有实现，但不代表所有模型、环境和任务组合均经过端到端验证。

## 安装与快速开始

需要 Python 3.10+。在本仓库根目录安装：

```bash
python -m pip install -e .
# 开发环境可使用：python -m pip install -e '.[dev]'
litecode --help
```

在 **macOS** 的项目目录中运行（不要在主目录或文件系统根目录运行）：

```bash
litecode-extra config setup             # 首次使用：设置模型名和 API key
litecode -t "fix the failing test in tests/test_foo.py"
litecode                                # 交互式输入任务
```

模型名应带 provider 前缀（如 `openai/...`）；按所选模型提供对应的 API key，也可通过环境变量设置。全局配置位于系统用户配置目录 `lite-code-agent/.env`，可用 `LITECODE_GLOBAL_CONFIG_DIR` 更改目录。`litecode-extra config` 提供配置管理命令；无交互终端时先在交互终端完成 `config setup`。可用 `-m/--model` 临时指定模型。

也支持 ChatGPT 账号接入（与 API key 配置不同）：

```bash
litecode-extra auth login
litecode -c litecode.yaml -c chatgpt.yaml
litecode-extra auth status
```

`chatgpt.yaml` 是内置的认证和模型配置叠加层；账号登录需要按提示完成授权，具体模型可用性取决于账号。交互会话中也有 `/login`、`/logout`、`/account` 命令。

## 运行方式与安全边界

默认配置 `litecode.yaml` 使用本地 **macOS Seatbelt 沙箱**：项目目录可写、网络访问默认关闭，额外可读/可写路径可通过环境配置指定。若系统不是 macOS、缺少 `/usr/bin/sandbox-exec` 或沙箱启动失败，程序会报错，**不会**自动退回无约束的本地执行。其他平台请配置适用的隔离环境；只有在明确接受风险时才使用 `--unsafe-local`，它允许工具在无沙箱的本地环境执行。模型 API 调用、账号授权及外部服务不受本地工具沙箱的网络策略保护；运行前请检查工作目录、权限与配置。

默认 `agent.mode: auto`，工具操作不逐项确认；`--auto-approve` 会显式选择该模式，并非开启沙箱的开关。运行模型可能产生费用，默认配置有 cost limit，可用 `--cost-limit` 调整。请勿将密钥或敏感数据放进可提交的轨迹或项目文件。

## 工具、配置与会话

内置 `ToolRegistry` 和显式工具：代码搜索、文件读取与编辑、补丁、Bash 等；默认启用的工具列表见 `src/litecode_agent/config/litecode.yaml`。Agent 具有工作记忆及上下文预算处理；终端支持全屏 UI 和斜杠命令，可用 `--no-tui` 切换为滚动输出。具体命令和参数以 `litecode --help` 为准。

默认使用内置 `litecode.yaml`。一旦指定 `-c/--config`，默认配置不会自动包含；要在默认配置上叠加其他设置，请显式写出它：

```bash
litecode -c litecode.yaml -c model.model_kwargs.temperature=0.5 -t "explain this project"
```

会话轨迹默认保存在全局配置目录的 `sessions/` 中，可用 `-o/--output` 指定输出文件。使用 `--resume` 从已有轨迹恢复，默认继续写入原文件：

```bash
litecode --resume /path/to/session.json
# 非交互运行中已结束的会话，继续执行时需给出新任务：
litecode --resume /path/to/session.json -t "next task"
```

恢复仅支持当前 `lite-code-agent-1` 轨迹格式；不要假定任意旧版或其他项目的轨迹可恢复。交互模式还提供 `/resume`。轨迹可能包含任务内容、工具输出和工作目录信息，分享前请审查。

## 命令与源码位置

| 命令 | 用途 |
| --- | --- |
| `litecode`（别名 `lite-code-agent`） | 运行 Agent |
| `litecode-extra`（别名 `litecode-e`） | 配置、认证、轨迹检查和评测入口 |

源码位于 `src/litecode_agent/`：`agents/` 是 Agent 流程，`models/` 是模型接口，`environments/` 是执行环境，`tools/` 是工具注册与实现，`memory/` 是工作记忆，`session/` 是轨迹加载与恢复，`terminal/` 是终端界面，`run/` 是命令入口。评测脚本可用作开发参考，不应视为与上游在同条件下的性能对照。

## 致谢

衍生自 Kilian Lieret 和 Carlos E. Jimenez 的 [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)，采用 MIT 许可，详见 `LICENSE.md`。上游文档介绍了继承的架构；此项目的新功能和默认行为请以本仓库源码与配置为准。
