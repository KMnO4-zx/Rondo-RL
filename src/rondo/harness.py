"""六张配方表：每个 harness 的环境变量 + 配置文件 + 命令行；还有下载 harness 本体和 Node。

    python -m rondo.harness     把两份 Node、六个 harness 和 ripgrep 下载到 harnesses/。第一次运行前做一次；
                                升级 harness 就改 harnesses/package.json 里的版本，再跑一遍

harnesses/ 整个目录只读挂进每个容器的 /opt/rondo（见 box.py）：容器里不下载、不联网，换哪个任务镜像都一样。
六个 harness 共同的约定：

- 模型名只是个标签，shim 始终采样 PyTRIO 上的那一个模型。
- API key 就是 session id，shim 靠它把请求归到 session。
- 配置文件每个 session 在容器里现写，放在 /home/rondo/<session_id>/ 下，容器销毁即丢。不放 /tmp 下：
  Codex 不肯在临时目录下建自己的辅助程序，每个 session 都会为此报一句 WARNING。
"""

import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 仓库根目录
HARNESSES = ROOT / "harnesses"
MOUNT = "/opt/rondo"  # harnesses/ 在容器里的位置
SHIM = "http://host.docker.internal:9000"  # 容器看得到的 shim 地址
MODEL = "Rondo-Model"  # harness 请求里的统一标签；实际模型由 shim 的 PyTRIO sampler 决定
NODE = "v22.20.0"
NODE24 = "v24.22.3"  # DeepSeek Harness 要求 Node >= 24.9；Codex 的启动器和 pi 用的 Node 22 留在 22 上不动
OPENCODE = "1.19.6"  # 和 harnesses/package.json 里 pin 的 opencode-linux-x64 同一个版本（test_harness.py 核对）
RIPGREP = "15.1.0"  # OpenCode 的 glob / grep 工具要用 ripgrep，它自己不带；版本和 OpenCode 会去 GitHub 下载的那个一致


def claude_code(sid: str, home: str, instruction: str, mcp=None):
    """Claude Code 使用 Anthropic Messages 协议。--bare（精简模式）：不连插件、不加载 skills 和 MCP，prompt 短而稳定。"""
    env = {
        "ANTHROPIC_BASE_URL": SHIM,
        "ANTHROPIC_API_KEY": sid,
        "ANTHROPIC_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
        "CLAUDE_CODE_SUBAGENT_MODEL": MODEL,
        "CLAUDE_CONFIG_DIR": f"{home}/claude",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "IS_SANDBOX": "1",  # 容器里通常是 root；没有它 Claude Code 不接受 --dangerously-skip-permissions
    }
    # 六个 harness 的命令都是任务在最后一个参数
    command = [
        "claude", "-p", "--output-format", "stream-json", "--verbose", "--bare",
        "--dangerously-skip-permissions", instruction,
    ]
    files = {}
    if mcp:
        path = f"{home}/claude/mcp.json"
        files[path] = json.dumps({"mcpServers": {
            name: {"type": "http", "url": server["url"], "headers": server.get("headers", {})}
            for name, server in mcp.items()
        }})
        command[-1:-1] = ["--mcp-config", path, "--strict-mcp-config"]
    return env, files, command


def codex(
    sid: str, home: str, instruction: str, mcp=None, context_window=None, compact_token_limit=None,
    reasoning_effort=None, robot=False,
):
    """Codex 使用 OpenAI Responses 协议。自定义一个 provider 把地址指到 shim，key 从环境变量 RONDO_API_KEY 读。
    不用自带的 openai provider：它会先用 WebSocket 连 /responses，连不上才退回 HTTP，每个 session 白等十几秒。"""
    env = {"CODEX_HOME": f"{home}/codex", "RONDO_API_KEY": sid}
    config = f"""model_provider = "rondo"
check_for_update_on_startup = false
analytics.enabled = false
web_search = "disabled"
"""
    if context_window is not None:
        config += f"model_context_window = {context_window}\n"
    if compact_token_limit is not None:
        config += f"model_auto_compact_token_limit = {compact_token_limit}\n"
    if reasoning_effort is not None:
        config += f"model_reasoning_effort = {json.dumps(reasoning_effort)}\n"
    if robot:
        config += 'approval_policy = "never"\nsandbox_mode = "read-only"\n'
    config += f"""
[model_providers.rondo]
name = "rondo"
base_url = "{SHIM}/v1"
env_key = "RONDO_API_KEY"
wire_api = "responses"

[features]
multi_agent = false
apps = false
"""
    for name, server in (mcp or {}).items():
        config += f'\n[mcp_servers.{name}]\nurl = {json.dumps(server["url"])}\n'
        for key in ("required", "startup_timeout_sec", "tool_timeout_sec", "default_tools_approval_mode"):
            if key in server:
                config += f"{key} = {json.dumps(server[key])}\n"
        if headers := server.get("headers"):
            config += f"[mcp_servers.{name}.http_headers]\n"
            config += "".join(f"{json.dumps(key)} = {json.dumps(value)}\n" for key, value in headers.items())
    files = {f"{home}/codex/config.toml": config}
    command = ["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check"]
    command += (
        ["--sandbox", "read-only", "--disable", "shell_tool"]
        if robot else ["--dangerously-bypass-approvals-and-sandbox"]
    )
    command += ["--model", MODEL, "--", instruction]
    return env, files, command


def kimi_code(sid: str, home: str, instruction: str, mcp=None):
    """Kimi Code 使用 OpenAI Chat Completions。-p 非交互运行，自动审批常规工具；子 agent、联网和 skills 关闭。"""
    env = {
        "KIMI_CODE_HOME": f"{home}/kimi-code",
        "RONDO_API_KEY": sid,
        "KIMI_CODE_NO_AUTO_UPDATE": "1",
        "KIMI_DISABLE_TELEMETRY": "1",
    }
    files = {
        f"{home}/kimi-code/config.toml": f"""default_model = "rondo"
auto_session_title = false
merge_all_available_skills = false
builtin_product_skills = false
telemetry = false

[providers.rondo]
type = "openai"
base_url = "{SHIM}/v1"
api_key_env = "RONDO_API_KEY"

[models.rondo]
provider = "rondo"
model = "{MODEL}"
max_context_size = 262144
capabilities = ["thinking", "tool_use", "image_in"]

[tools]
disabled = ["Agent", "AgentSwarm", "WebSearch", "FetchURL", "Skill"]

[watch]
enabled = false
""",
    }
    if mcp:
        files[f"{home}/kimi-code/mcp.json"] = json.dumps({"mcpServers": {
            name: {"url": server["url"], "headers": server.get("headers", {})}
            for name, server in mcp.items()
        }})
    command = [
        "kimi", "--output-format", "stream-json", "--skills-dir", f"{home}/kimi-code",
        "--prompt", instruction,
    ]
    return env, files, command


def pi(sid: str, home: str, instruction: str, mcp=None):
    """pi 使用 OpenAI Chat Completions 协议。它的配置都在 $HOME/.pi 下，把 HOME 指到 session 私有目录即可。"""
    assert not mcp, "pi 0.73.1 has no built-in MCP support"
    env = {"HOME": home, "PI_OFFLINE": "1"}
    files = {
        f"{home}/.pi/agent/models.json": json.dumps(
            {
                "providers": {
                    "rondo": {
                        "baseUrl": f"{SHIM}/v1",
                        "api": "openai-completions",
                        "apiKey": sid,
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                            "maxTokensField": "max_tokens",
                        },
                        "models": [
                            {
                                "id": MODEL,
                                "contextWindow": 262144,
                                "maxTokens": 8192,  # pi 对单次回复上限的预期；真正的上限是 config.yaml 的 max_tokens
                                "reasoning": True,
                                "input": ["text", "image"],
                            }
                        ],
                    }
                }
            },
            indent=2,
        ),
    }
    command = [
        "pi", "--print", "--mode", "json", "--no-session",
        "--no-extensions", "--no-skills", "--no-prompt-templates",
        "--provider", "rondo", "--model", MODEL, instruction,
    ]
    return env, files, command


def opencode(sid: str, home: str, instruction: str, mcp=None):
    """OpenCode 使用 OpenAI Chat Completions 协议。配置在 $HOME/.config/opencode 下，把 HOME 指到 session 私有目录。
    npm 上的 latest（1.19.6）是 V1：官网文档写的是 V2 的配置格式，V1 的文档看 GitHub 上 v1.19.6 这个 tag。"""
    env = {"HOME": home, "RONDO_API_KEY": sid, "OPENCODE_DISABLE_MODELS_FETCH": "true"}  # 启动时不去 models.dev 拉模型目录
    files = {
        f"{home}/.config/opencode/opencode.json": json.dumps(
            {
                "model": f"rondo/{MODEL}",
                "mcp": {
                    name: {"type": "remote", "url": server["url"], "headers": server.get("headers", {})}
                    for name, server in (mcp or {}).items()
                },
                "provider": {
                    "rondo": {
                        "name": "rondo",
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {"baseURL": f"{SHIM}/v1", "apiKey": "{env:RONDO_API_KEY}"},
                        "models": {
                            MODEL: {
                                "name": MODEL,
                                "attachment": True,
                                "modalities": {"input": ["text", "image"], "output": ["text"]},
                                "limit": {"context": 262144, "output": 8192},  # 同 pi：真正的上限是 config.yaml 的 max_tokens
                            }
                        },
                    }
                },
                # 默认什么工具都给，只有 doom_loop 和 external_directory 要人批准（run 没人批准）。
                # 子 agent（task）、联网抓网页、skills 不给：和其他 harness 的精简模式对齐，请求都属于同一条链
                "permission": {
                    "task": "deny",
                    "webfetch": "deny",
                    "skill": "deny",
                    "external_directory": "allow",
                    "doom_loop": "allow",
                },
                "compaction": {"auto": False, "prune": False},  # 压缩上下文、裁剪工具输出都会改写历史，请求接不上前面的链
                "agent": {"title": {"disable": True}},  # 起标题的子 agent：一次不在链上的额外请求
                "snapshot": False,
                "autoupdate": False,
                "share": "disabled",
            },
            indent=2,
        ),
        # OpenCode 每次启动都在后台往配置目录里 npm install 自己的插件包 @opencode-ai/plugin（要联网）。
        # 目录里已经有 node_modules、lock 文件里又记着这个包，它就当作装过了
        f"{home}/.config/opencode/node_modules/.keep": "",
        f"{home}/.config/opencode/package-lock.json": json.dumps(
            {"packages": {"": {"dependencies": {"@opencode-ai/plugin": OPENCODE}}}}
        ),
    }
    # ripgrep 不随 OpenCode 发布：找不到就去 GitHub 下载，这里指向挂进来的那一份。
    # 任务从 stdin 传：opencode run 把命令行上的任务当成几个词拆开再加引号拼回去，引号、反斜杠都被改写
    command = [
        "bash", "-c",
        f"mkdir -p {home}/.cache/opencode/bin && ln -s {MOUNT}/ripgrep/rg {home}/.cache/opencode/bin/rg\n"
        f'printf %s "$1" | exec opencode run --format json --model rondo/{MODEL}',
        "rondo",  # bash -c 的 $0；任务在 $1
        instruction,
    ]
    return env, files, command


def dsh(sid: str, home: str, instruction: str, mcp=None):
    """DeepSeek Harness（dsh）使用 OpenAI Chat Completions 协议：它的模型适配器 llm-pi-ai 就是 pi 用的那个库，兼容开关同 pi。
    配置是 Cordis 的 patch 列表：组合包（base + headless）之上再叠 $DSH_HOME/cordis.patch.yml 这一层，这里只写这一层。
    patch 换掉目标行的整个 config，不是逐键合并。headless profile 第一次用时自动在 $DSH_HOME/profiles/headless 下初始化，
    不联网、不装包。"""
    env = {"DSH_HOME": f"{home}/dsh", "RONDO_API_KEY": sid, "DSH_TELEMETRY_DISABLED": "1"}
    files = {
        # 内容是 JSON：JSON 也是合法的 YAML
        f"{home}/dsh/cordis.patch.yml": json.dumps(
            [
                *[
                    {"insert": [{
                        "id": f"rondo-mcp-{name}",
                        "name": "@deepseek-ai/dsh-mcp-client",
                        "config": {
                            "serverName": name,
                            "transport": "streamable-http",
                            "url": server["url"],
                            "headers": server.get("headers", {}),
                        },
                    }]}
                    for name, server in (mcp or {}).items()
                ],
                {
                    "id": "llm-pi-ai",
                    "config": {
                        "providers": {
                            "rondo": {
                                "apiKeyEnv": "RONDO_API_KEY",
                                "api": "openai-completions",
                                "baseURL": f"{SHIM}/v1",
                                "compat": {
                                    "supportsDeveloperRole": False,
                                    "supportsReasoningEffort": False,
                                    "maxTokensField": "max_tokens",
                                },
                                "models": [
                                    {
                                        "id": MODEL,
                                        "contextWindow": 262144,
                                        "maxTokens": 8192,  # 同 pi：真正的上限是 config.yaml 的 max_tokens
                                        "input": ["text", "image"],
                                    }
                                ],
                            }
                        }
                    },
                },
                {"id": "agent-default-model", "config": {"provider": "rondo", "model": MODEL}},
                # 精简模式，和其他 harness 对齐：子 agent、联网、skills 不给，请求都属于同一条链
                *[
                    {"id": row, "disabled": True}
                    for row in (
                        "session-title-llm",  # 第一条消息之后另发一次请求给 session 起标题
                        "tool-subagent",
                        "tool-subagent-fork",
                        "tool-agent-team",
                        "tool-subagent-control",
                        "tool-workflow",
                        "tool-web",
                        "tool-skill",
                    )
                ],
                # applyPatch: false 是组合包里原有的值；图片由支持视觉输入的 shim 接收
                {"id": "tool-fs", "config": {"applyPatch": False, "readImage": True}},
                # 自动压缩会改写历史；压缩时才跑的工具输出裁剪也一并不跑了
                {"id": "compaction-basic", "config": {"auto": False}},
            ],
            indent=2,
        )
    }
    # dsh 用 node24/：命令里把 node24/bin 放到 PATH 最前面。
    # 沙箱和审批全关（同 Codex、Claude Code），任务从 stdin 传
    command = [
        "bash", "-c",
        f"export PATH={MOUNT}/node24/bin:$PATH\n"
        'printf %s "$1" | exec dsh headless --json --permission-mode danger-full-access --approval-policy never -',
        "rondo",  # bash -c 的 $0；任务在 $1
        instruction,
    ]
    return env, files, command


RECIPES = {"claude_code": claude_code, "codex": codex, "kimi_code": kimi_code, "pi": pi, "opencode": opencode, "dsh": dsh}


def script(
    name: str, sid: str, task: dict, mcp=None, context_window=None, compact_token_limit=None,
    reasoning_effort=None,
) -> str:
    """一个 session 在容器里执行的整段 bash：设环境变量、写配置文件、任务的 setup、进工作目录、启动 harness。"""
    mcp = task.get("mcp", mcp)
    env, files, command = RECIPES[name](
        sid, f"/home/rondo/{sid}", task["instruction"], mcp,
        **({
            "context_window": context_window, "compact_token_limit": compact_token_limit,
            "reasoning_effort": reasoning_effort, "robot": "robot" in task,
        } if name == "codex" else {}),
    )
    lines = [f"export PATH={MOUNT}/node/bin:{MOUNT}/node_modules/.bin:$PATH"]
    lines += [f"export {key}={shlex.quote(value)}" for key, value in env.items()]
    for path, content in files.items():
        lines.append(f"mkdir -p {shlex.quote(str(Path(path).parent))}")
        lines.append(f"cat > {shlex.quote(path)} <<'RONDO'\n{content}\nRONDO")
    if task["setup"]:
        lines.append(task["setup"])
    lines.append(f"cd {shlex.quote(task['repo'])}")
    lines.append(" ".join(shlex.quote(part) for part in command))
    return "\n".join(lines) + "\n"


def install() -> None:
    """下载两份 Node、六个 harness 和 ripgrep。要在 linux-x64 + glibc 的机器上做：npm 按当前系统挑平台包。"""
    for version, name in ((NODE, "node"), (NODE24, "node24")):
        target = HARNESSES / name
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            f"curl -fsSL https://nodejs.org/dist/{version}/node-{version}-linux-x64.tar.xz"
            f" | tar -xJ --strip-components=1 -C {shlex.quote(str(target))}",
            shell=True,
            check=True,
        )
    # --ignore-scripts：不执行包里的安装脚本。Claude Code 的 postinstall 只是把占位脚本 bin/claude.exe
    # 换成原生二进制的硬链接，这里照样做。
    # npm 会为 dsh 报一句 EBADENGINE（机器上的 Node 比 24.9 旧）：只是警告，容器里它用的是 node24/
    subprocess.run(["npm", "ci", "--prefix", str(HARNESSES), "--ignore-scripts"], check=True)
    launcher = HARNESSES / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
    launcher.unlink()
    launcher.hardlink_to(HARNESSES / "node_modules/@anthropic-ai/claude-code-linux-x64/claude")
    # OpenCode pin 的是平台包 opencode-linux-x64，它不声明 bin：补上官方入口 opencode-ai 的那条软链。
    # 不用 opencode-ai：它还会装一份用不上的 opencode-linux-x64-baseline，又 200 MB
    (HARNESSES / "node_modules/.bin/opencode").symlink_to("../opencode-linux-x64/bin/opencode")
    ripgrep = HARNESSES / "ripgrep"
    ripgrep.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        f"curl -fsSL https://github.com/BurntSushi/ripgrep/releases/download/{RIPGREP}"
        f"/ripgrep-{RIPGREP}-x86_64-unknown-linux-musl.tar.gz"
        f" | tar -xz --strip-components=1 -C {shlex.quote(str(ripgrep))}",
        shell=True,
        check=True,
    )


if __name__ == "__main__":
    install()
