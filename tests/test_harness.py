"""harness.py 的配方脚本和 config.py。脚本真的能跑通，由 test_rollout.py 里的假 harness 验证。"""

import json
import re
import shlex
import subprocess
import tomllib
from itertools import islice
from pathlib import Path

import pytest

from rondo import config, harness

ROOT = Path(__file__).parents[1]
SID = "a1b2c3-0000-00-00"
NASTY = 'Fix "this" `now`; $(rm -rf /) \n第二行 \\ 100%\n'  # 任务里的引号、反引号、美元、换行都要原样传到
TASK = {"instruction": NASTY, "repo": "/work", "setup": "mkdir -p /work"}
BIN = {"claude_code": "claude", "codex": "codex", "kimi_code": "kimi", "pi": "pi", "opencode": "bash", "dsh": "bash"}
HOME = f"/home/rondo/{SID}"
FILES = {
    "claude_code": [],
    "codex": ["codex/config.toml"],
    "kimi_code": ["kimi-code/config.toml"],
    "pi": [".pi/agent/models.json"],
    "opencode": [
        ".config/opencode/opencode.json",
        ".config/opencode/node_modules/.keep",
        ".config/opencode/package-lock.json",
    ],
    "dsh": ["dsh/cordis.patch.yml"],
}
# session id 是交给 harness 的 API key：Claude Code 用专用环境变量，Codex、Kimi Code、OpenCode、DeepSeek Harness 用 RONDO_API_KEY，pi 从配置文件读
KEY = {
    "claude_code": f"export ANTHROPIC_API_KEY={SID}",
    "codex": f"export RONDO_API_KEY={SID}",
    "kimi_code": f"export RONDO_API_KEY={SID}",
    "pi": f'"apiKey": "{SID}"',
    "opencode": f"export RONDO_API_KEY={SID}",
    "dsh": f"export RONDO_API_KEY={SID}",
}


@pytest.mark.parametrize("name", list(harness.RECIPES))
def test_script_sets_up_the_recipe_and_passes_the_task_verbatim(name):
    text = harness.script(name, SID, TASK)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)  # 是合法的 bash

    lines = text.splitlines()
    assert lines[0] == "export PATH=/opt/rondo/node/bin:/opt/rondo/node_modules/.bin:$PATH"
    at = lines.index("mkdir -p /work")  # setup → 工作目录 → harness，顺序不变
    assert lines[at + 1] == "cd /work"
    command = "\n".join(lines[at + 2 :])
    assert shlex.split(command)[0] == BIN[name]
    assert shlex.split(command)[-1] == NASTY  # 任务是最后一个参数，一个字符都没变

    # 配置文件写在 session 私有目录里，内容是合法的 JSON / TOML，指向 shim；key 就是 session id
    files = dict(re.findall(r"cat > (\S+) <<'RONDO'\n(.*?)\nRONDO", text, re.S))
    assert [path.removeprefix(f"{HOME}/") for path in files] == FILES[name]
    for path, content in islice(files.items(), 1):  # 每个配方的第一个文件是配置文件；opencode 另有两个占位文件
        (tomllib.loads if path.endswith(".toml") else json.loads)(content)
        assert harness.SHIM in content
    assert KEY[name] in text


def test_recipes_pin_the_harness_down():
    assert harness.MODEL == "Rondo-Model"
    home = HOME
    env, files, _ = harness.claude_code(SID, home, "t")
    assert env["ANTHROPIC_API_KEY"] == SID and env["ANTHROPIC_BASE_URL"] == harness.SHIM
    assert env["IS_SANDBOX"] == "1" and env["CLAUDE_CONFIG_DIR"] == f"{home}/claude"

    env, files, command = harness.codex(SID, home, "t")
    codex = tomllib.loads(files[f"{home}/codex/config.toml"])
    provider = codex["model_providers"]["rondo"]
    assert (codex["model_provider"], provider["wire_api"], provider["env_key"]) == ("rondo", "responses", "RONDO_API_KEY")
    assert provider["base_url"] == f"{harness.SHIM}/v1" and env == {"CODEX_HOME": f"{home}/codex", "RONDO_API_KEY": SID}
    assert command[-2:] == ["--", "t"] and "--json" in command

    env, files, command = harness.kimi_code(SID, home, "t")
    kimi = tomllib.loads(files[f"{home}/kimi-code/config.toml"])
    assert env == {
        "KIMI_CODE_HOME": f"{home}/kimi-code",
        "RONDO_API_KEY": SID,
        "KIMI_CODE_NO_AUTO_UPDATE": "1",
        "KIMI_DISABLE_TELEMETRY": "1",
    }
    assert kimi["default_model"] == "rondo" and kimi["auto_session_title"] is False
    assert kimi["providers"]["rondo"] == {
        "type": "openai",
        "base_url": f"{harness.SHIM}/v1",
        "api_key_env": "RONDO_API_KEY",
    }
    assert kimi["models"]["rondo"] == {
        "provider": "rondo",
        "model": harness.MODEL,
        "max_context_size": 262144,
        "capabilities": ["thinking", "tool_use", "image_in"],
    }
    assert kimi["tools"]["disabled"] == ["Agent", "AgentSwarm", "WebSearch", "FetchURL", "Skill"]
    assert (kimi["merge_all_available_skills"], kimi["builtin_product_skills"], kimi["telemetry"]) == (False, False, False)
    assert command == [
        "kimi", "--output-format", "stream-json", "--skills-dir", f"{home}/kimi-code", "--prompt", "t",
    ]

    env, files, command = harness.pi(SID, home, "t")
    provider = json.loads(files[f"{home}/.pi/agent/models.json"])["providers"]["rondo"]
    assert (env["HOME"], env["PI_OFFLINE"]) == (home, "1")
    assert (provider["baseUrl"], provider["apiKey"], provider["api"]) == (f"{harness.SHIM}/v1", SID, "openai-completions")
    assert provider["models"][0]["reasoning"] is True and "--thinking" not in command
    assert provider["models"][0]["input"] == ["text", "image"]
    assert command[-3:] == ["--model", harness.MODEL, "t"]

    env, files, command = harness.opencode(SID, home, "t")
    opencode = json.loads(files[f"{home}/.config/opencode/opencode.json"])
    provider = opencode["provider"]["rondo"]
    assert (env["HOME"], env["RONDO_API_KEY"], env["OPENCODE_DISABLE_MODELS_FETCH"]) == (home, SID, "true")
    assert (opencode["model"], provider["npm"]) == (f"rondo/{harness.MODEL}", "@ai-sdk/openai-compatible")
    assert (provider["options"]["baseURL"], provider["options"]["apiKey"]) == (f"{harness.SHIM}/v1", "{env:RONDO_API_KEY}")
    model = provider["models"][harness.MODEL]
    assert model["attachment"] is True
    assert model["modalities"] == {"input": ["text", "image"], "output": ["text"]}
    assert opencode["permission"]["task"] == "deny" and opencode["compaction"] == {"auto": False, "prune": False}
    assert opencode["agent"]["title"] == {"disable": True}
    # 让 OpenCode 以为插件包已经装好、不用再联网 npm install 的两个占位文件；写的版本就是 pin 的那个
    pinned = json.loads((harness.HARNESSES / "package.json").read_text())["dependencies"]["opencode-linux-x64"]
    assert harness.OPENCODE == pinned
    assert files[f"{home}/.config/opencode/node_modules/.keep"] == ""
    assert json.loads(files[f"{home}/.config/opencode/package-lock.json"]) == {
        "packages": {"": {"dependencies": {"@opencode-ai/plugin": pinned}}}
    }
    # ripgrep 指向挂进来的那一份；任务经 stdin 传给 opencode，它在命令行上还是最后一个参数
    assert command[:2] == ["bash", "-c"] and command[-2:] == ["rondo", "t"]
    assert command[2] == (
        f"mkdir -p {home}/.cache/opencode/bin && ln -s {harness.MOUNT}/ripgrep/rg {home}/.cache/opencode/bin/rg\n"
        f'printf %s "$1" | exec opencode run --format json --model rondo/{harness.MODEL}'
    )

    env, files, command = harness.dsh(SID, home, "t")
    patch = {row["id"]: row for row in json.loads(files[f"{home}/dsh/cordis.patch.yml"])}
    provider = patch["llm-pi-ai"]["config"]["providers"]["rondo"]
    assert env == {"DSH_HOME": f"{home}/dsh", "RONDO_API_KEY": SID, "DSH_TELEMETRY_DISABLED": "1"}
    assert (provider["api"], provider["apiKeyEnv"], provider["baseURL"]) == ("openai-completions", "RONDO_API_KEY", f"{harness.SHIM}/v1")
    assert provider["compat"] == {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
    }
    assert provider["models"] == [{"id": harness.MODEL, "contextWindow": 262144, "maxTokens": 8192, "input": ["text", "image"]}]
    assert patch["agent-default-model"]["config"] == {"provider": "rondo", "model": harness.MODEL}
    assert patch["tool-fs"]["config"] == {"applyPatch": False, "readImage": True}
    # 精简模式：起标题的那次额外请求、子 agent、联网、skills 都关掉；自动压缩也关掉
    assert patch["session-title-llm"] == {"id": "session-title-llm", "disabled": True}
    assert patch["compaction-basic"] == {"id": "compaction-basic", "config": {"auto": False}}
    # dsh 要 Node 24：PATH 最前面换成 node24/。沙箱、审批全关；任务经 stdin 传，命令行上还是最后一个参数
    assert command[:2] == ["bash", "-c"] and command[-2:] == ["rondo", "t"]
    assert command[2] == (
        f"export PATH={harness.MOUNT}/node24/bin:$PATH\n"
        'printf %s "$1" | exec dsh headless --json --permission-mode danger-full-access --approval-policy never -'
    )


def test_optional_remote_mcp_recipes():
    home = HOME
    mcp = {"robot": {
        "url": "http://127.0.0.1:18002/mcp",
        "headers": {"Authorization": "Bearer test-token"},
    }}
    expected = {"url": mcp["robot"]["url"], "headers": mcp["robot"]["headers"]}

    _, files, command = harness.claude_code(SID, home, "t", mcp)
    path = f"{home}/claude/mcp.json"
    assert json.loads(files[path]) == {"mcpServers": {"robot": {"type": "http", **expected}}}
    assert command[-4:-1] == ["--mcp-config", path, "--strict-mcp-config"]
    assert "--bare" in command

    _, files, _ = harness.codex(SID, home, "t", mcp)
    codex = tomllib.loads(files[f"{home}/codex/config.toml"])
    assert codex["mcp_servers"]["robot"] == {
        "url": mcp["robot"]["url"], "http_headers": mcp["robot"]["headers"],
    }

    _, files, _ = harness.kimi_code(SID, home, "t", mcp)
    kimi = json.loads(files[f"{home}/kimi-code/mcp.json"])
    assert kimi == {"mcpServers": {"robot": expected}}

    _, files, _ = harness.opencode(SID, home, "t", mcp)
    opencode = json.loads(files[f"{home}/.config/opencode/opencode.json"])
    assert opencode["mcp"] == {"robot": {"type": "remote", **expected}}

    _, files, _ = harness.dsh(SID, home, "t", mcp)
    rows = json.loads(files[f"{home}/dsh/cordis.patch.yml"])
    inserted = next(row["insert"][0] for row in rows if "insert" in row)
    assert inserted["name"] == "@deepseek-ai/dsh-mcp-client"
    assert inserted["config"] == {
        "serverName": "robot", "transport": "streamable-http", **expected,
    }

    with pytest.raises(AssertionError, match="no built-in MCP"):
        harness.pi(SID, home, "t", mcp)

    script = harness.script("codex", SID, TASK, mcp)
    assert mcp["robot"]["url"] in script and "test-token" in script
    overridden = TASK | {"mcp": {"robot": {"url": "http://session/mcp"}}}
    assert "http://session/mcp" in harness.script("codex", SID, overridden, mcp)


def test_config_loads_the_tasks_from_the_example():
    cfg = config.load(ROOT / "examples/smoke/config.yaml")
    assert cfg.path == ROOT / "examples/smoke/config.yaml"
    assert cfg.model == "Qwen/Qwen3.5-4B:peft:256k"
    assert [task["id"] for task in cfg.tasks] == ["hello"]
    assert (cfg.harness, cfg.tasks_per_step, cfg.sessions_per_task, cfg.swanlab["mode"]) == ("claude_code", 1, 4, "online")


def test_config_without_model_uses_the_legacy_default(tmp_path):
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    text = (ROOT / "examples/smoke/config.yaml").read_text()
    path = tmp_path / "legacy.yaml"
    path.write_text("".join(line for line in text.splitlines(keepends=True) if not line.startswith("model:")))

    assert config.load(path).model == config.DEFAULT_MODEL == "Qwen/Qwen3.5-4B:peft:256k"


def test_config_keys_must_match_trainconfig(tmp_path):
    """多了键、少了无默认值键都直接报错：配置里的每一项都有着落。"""
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    text = (ROOT / "examples/smoke/config.yaml").read_text()
    (tmp_path / "extra.yaml").write_text(text + "surprise: 1\n")
    (tmp_path / "missing.yaml").write_text("".join(line for line in text.splitlines(keepends=True) if not line.startswith("lr:")))
    with pytest.raises(TypeError, match="surprise"):
        config.load(tmp_path / "extra.yaml")
    with pytest.raises(TypeError, match="lr"):
        config.load(tmp_path / "missing.yaml")



def test_codex_context_budget_is_written_from_yaml_values():
    _, files, _ = harness.codex(
        SID, HOME, "t", context_window=65536, compact_token_limit=57344,
    )
    codex = tomllib.loads(files[f"{HOME}/codex/config.toml"])
    assert codex["model_context_window"] == 65536
    assert codex["model_auto_compact_token_limit"] == 57344

    script = harness.script(
        "codex", SID, TASK, context_window=65536, compact_token_limit=57344,
    )
    assert "model_context_window = 65536" in script
    assert "model_auto_compact_token_limit = 57344" in script

    _, files, _ = harness.codex(SID, HOME, "t")
    legacy = tomllib.loads(files[f"{HOME}/codex/config.toml"])
    assert "model_context_window" not in legacy
    assert "model_auto_compact_token_limit" not in legacy


def test_robot_codex_is_read_only_and_disables_shell():
    mcp = {"robot": {
        "url": "http://127.0.0.1:1234/mcp", "required": True,
        "startup_timeout_sec": 120, "tool_timeout_sec": 300,
        "default_tools_approval_mode": "approve",
    }}
    _, files, command = harness.codex(SID, HOME, "t", mcp, reasoning_effort="medium", robot=True)
    codex = tomllib.loads(files[f"{HOME}/codex/config.toml"])
    assert codex["sandbox_mode"] == "read-only" and codex["model_reasoning_effort"] == "medium"
    assert codex["mcp_servers"]["robot"]["required"] is True
    assert codex["mcp_servers"]["robot"]["tool_timeout_sec"] == 300
    assert command[command.index("--sandbox") + 1] == "read-only"
    assert command[command.index("--disable") + 1] == "shell_tool"
    assert "--dangerously-bypass-approvals-and-sandbox" not in command


def test_context_and_compaction_options_are_loaded_from_config(tmp_path):
    source = (ROOT / "examples/smoke/config.yaml").read_text()
    source = source.replace("context_window: null", "context_window: 65536", 1)
    source = source.replace("compact_token_limit: null", "compact_token_limit: 57344", 1)
    source = source.replace("max_compactions: null", "max_compactions: 2", 1)
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = tmp_path / "config.yaml"
    path.write_text(source)

    cfg = config.load(path)
    assert (cfg.context_window, cfg.compact_token_limit, cfg.max_compactions) == (65536, 57344, 2)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("context_window", 0, "context_window"),
    ("context_window", True, "context_window"),
    ("compact_token_limit", 0, "compact_token_limit"),
    ("compact_token_limit", 57344, "requires context_window"),
    ("max_compactions", -1, "max_compactions"),
])
def test_context_and_compaction_options_are_validated(field, value, message):
    cfg = config.load(ROOT / "examples/smoke/config.yaml")
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=message):
        cfg.__post_init__()


def test_compaction_threshold_must_fit_inside_the_context_window():
    cfg = config.load(ROOT / "examples/smoke/config.yaml")
    cfg.context_window = cfg.compact_token_limit = 65536
    with pytest.raises(ValueError, match="smaller than context_window"):
        cfg.__post_init__()
