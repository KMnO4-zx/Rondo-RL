"""假的 harness（离线测试用）：名字叫 claude / codex / kimi / pi / opencode / dsh，按各自的 API 规范和 shim 走一个两轮的工具循环。

第 1 轮：发任务 → shim 回一个 write_file 的工具调用 → 按模式执行；
第 2 轮：带上工具结果再发 → shim 回一句话 → 往 stdout 打一行 JSON，退出。
连 shim 用的地址和 key 都从真的配方写出来的环境变量、配置文件里读。

行为由环境变量 FAKE_AGENT_MODES 决定（JSON，按 session id 的最后两位查）：
    solve  把文件写出来（任务完成）     idle   工具调用失败，什么都不改
    crash  和 solve 一样把文件写出来，但最后以退出码 3 结束     hang  第 1 轮之后卡住，直到被杀

FAKE_AGENT_IMAGE 设为 data URI 时，第二轮按当前 harness 的原生协议在工具结果里带回图片。
FAKE_AGENT_COMPACT=1 时，在第二轮前多发一次带 Codex compaction metadata 的请求。
"""

import json
import os
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))  # samples.py 要用 pytrio_shim
from samples import APIS, fresh, read_sse  # noqa: E402

HANG_SECONDS = 30
PATHS = {"anthropic": "/v1/messages", "responses": "/v1/responses", "chat": "/v1/chat/completions"}


def target(name: str) -> tuple[str, str, str]:
    """(api 名, shim 的根地址, session id)：都从配方的产物里读出来。"""
    if name == "claude":
        return "anthropic", os.environ["ANTHROPIC_BASE_URL"], os.environ["ANTHROPIC_API_KEY"]
    if name == "codex":
        with open(f"{os.environ['CODEX_HOME']}/config.toml", "rb") as f:
            base = tomllib.load(f)["model_providers"]["rondo"]["base_url"]
        return "responses", base, os.environ["RONDO_API_KEY"]
    if name == "kimi":
        with open(f"{os.environ['KIMI_CODE_HOME']}/config.toml", "rb") as f:
            provider = tomllib.load(f)["providers"]["rondo"]
        assert provider["api_key_env"] == "RONDO_API_KEY"
        return "chat", provider["base_url"], os.environ["RONDO_API_KEY"]
    if name == "opencode":
        with open(f"{os.environ['HOME']}/.config/opencode/opencode.json") as f:
            options = json.load(f)["provider"]["rondo"]["options"]
        assert options["apiKey"] == "{env:RONDO_API_KEY}"  # 配置里写的是环境变量的名字，session id 本身从环境变量来
        return "chat", options["baseURL"], os.environ["RONDO_API_KEY"]
    if name == "dsh":
        with open(f"{os.environ['DSH_HOME']}/cordis.patch.yml") as f:
            rows = json.load(f)
        base = next(row for row in rows if row["id"] == "llm-pi-ai")["config"]["providers"]["rondo"]["baseURL"]
        return "chat", base, os.environ["RONDO_API_KEY"]
    with open(f"{os.environ['HOME']}/.pi/agent/models.json") as f:
        provider = json.load(f)["providers"]["rondo"]
    return "chat", provider["baseUrl"], provider["apiKey"]


def ask(api: str, base: str, key: str, body: dict) -> dict:
    """发一次请求，从 SSE 事件里读出回复。"""
    headers = {k: v.replace("SID", key) for k, v in APIS[api]["auth"].items()}
    request = urllib.request.Request(
        base.removesuffix("/v1") + PATHS[api],
        data=json.dumps(body).encode(),
        headers=headers | {"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return APIS[api]["reply"](read_sse(response.read().decode()))


def add_image(name: str, api: str, request: dict, text: str, uri: str) -> dict:
    header, data = uri.split(",", 1)
    mime = header[5:].removesuffix(";base64")
    if api == "responses":
        request["input"][-1]["output"] = [
            {"type": "text", "text": text},
            {"type": "image", "data": data, "mimeType": mime},
        ]
    elif api == "anthropic":
        result = next(block for block in request["messages"][-1]["content"] if block["type"] == "tool_result")
        result["content"] = [
            {"type": "text", "text": text},
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}},
        ]
    elif name in ("kimi", "opencode"):
        request["messages"][-1]["content"] = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": uri}},
        ]
    else:
        request["messages"].append({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": uri}}],
        })
    return request


def main() -> None:
    name = os.environ["FAKE_PROCESS"]
    api, base, key = target(name)
    mode = json.loads(os.environ.get("FAKE_AGENT_MODES", "{}")).get(os.environ["FAKE_SID"][-2:], "solve")

    request = fresh(api)
    reply = ask(api, base, key, request)
    [call] = reply["calls"]
    arguments = json.loads(call["arguments"])  # 三种 API 回传的参数都是 JSON 字符串
    if mode == "hang":
        time.sleep(HANG_SECONDS)
    if mode in ("solve", "crash"):
        path = os.environ["FAKE_FS"] + arguments["path"]  # 容器里的路径 = 本机的 <容器>/fs + 路径
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(arguments["content"])
        result = f"wrote {arguments['path']}"
    else:
        result = "[Tool Error] permission denied"
    following = APIS[api]["next"](request, reply, [result])
    if image := os.environ.get("FAKE_AGENT_IMAGE"):
        following = add_image(name, api, following, result, image)
    if os.environ.get("FAKE_AGENT_COMPACT") == "1":
        compacted = json.loads(json.dumps(following))
        compacted["client_metadata"] = {
            "x-codex-turn-metadata": json.dumps({"request_kind": "compaction"})
        }
        ask(api, base, key, compacted)
    reply = ask(api, base, key, following)
    task = sys.stdin.read() if name in ("opencode", "dsh") else sys.argv[-1]  # OpenCode、dsh 的任务从 stdin 来
    print(json.dumps({"type": "result", "mode": mode, "text": reply["text"], "task": task}))
    sys.exit(3 if mode == "crash" else 0)


if __name__ == "__main__":
    main()
