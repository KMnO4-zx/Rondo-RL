"""测试用的替身：假的 SamplingClient，和一个按三种 API 规范会读会写的最小"假 harness"。

请求样例在 requests/<api>.json：2026-11-27 用 examples/smoke 跑真实 rollout 时录下的，每个 harness 取
最后一次请求（Claude Code 2.1.332 --bare、Codex 0.172.0、pi 0.73.1）。结构和字段原样；
超过 120 字的文本（system 提示、工具描述这些长文）截到 120 字加省略号。
"""

import json
from pathlib import Path
from types import SimpleNamespace

from pytrio.types import SampleResponse, SampleSequence

from pytrio_shim.template import IM_END

REQUESTS = Path(__file__).parent / "requests"
MODEL = "Qwen/Qwen3.5-4B:peft:256k"
GENERATION_HEADER = "<|im_start|>assistant\n<think>\n"
# Qwen 在 prompt 已打开的思考块内续写；其中提到的调用不应交给 harness。
THINKING = "Consider <tool_call><function=example></function></tool_call> first.\n</think>\n\n"

# 每种 API 一段 4 轮的剧本，工具和参数类型照各自的样例来：
# 话说一半带工具调用 → 各种类型的参数 → 一轮里两个调用 → 只有话
SCRIPT = {
    "anthropic": [
        "I'll create the file.\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nprintf 'hello\\n' > /work/hello.txt\n</parameter>\n"
        "<parameter=timeout>\n120000\n</parameter>\n<parameter=dangerousDisableSandbox>\nfalse\n</parameter>\n</function>\n</tool_call>",
        '<tool_call>\n<function=Edit>\n<parameter=file_path>\n/work/hello.txt\n</parameter>\n<parameter=old_string>\nhello "world"\n</parameter>\n'
        "<parameter=new_string>\nhello {a: 1}\n\nline2\n</parameter>\n<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=Read>\n<parameter=file_path>\n/work/hello.txt\n</parameter>\n<parameter=offset>\n0\n</parameter>\n"
        "<parameter=limit>\n200\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=Bash>\n<parameter=command>\ncat /work/hello.txt\n</parameter>\n</function>\n</tool_call>",
        "Done. I created hello.txt.",
    ],
    "responses": [
        "I'll run it.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\necho \"hello\" > /work/hello.txt\n</parameter>\n"
        "<parameter=workdir>\n/work\n</parameter>\n<parameter=yield_time_ms>\n1000\n</parameter>\n<parameter=tty>\nfalse\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=write_stdin>\n<parameter=session_id>\n7\n</parameter>\n<parameter=chars>\nline1\nline2\n</parameter>\n"
        "<parameter=max_output_tokens>\n2000\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=exec_command>\n<parameter=cmd>\ncat hello.txt\n</parameter>\n<parameter=max_output_tokens>\n500\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=view_image>\n<parameter=path>\n/work/plot.png\n</parameter>\n</function>\n</tool_call>",
        "Done. I created hello.txt.",
    ],
    "chat": [
        "I'll create the file.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nprintf 'hello\\n' > hello.txt\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>",
        '<tool_call>\n<function=edit>\n<parameter=path>\nhello.txt\n</parameter>\n<parameter=edits>\n[{"oldText": "hello", "newText": "hello {a: 1}\\n\\nline2"}]\n</parameter>\n</function>\n</tool_call>',
        "<tool_call>\n<function=read>\n<parameter=path>\nhello.txt\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=command>\ncat hello.txt\n</parameter>\n</function>\n</tool_call>",
        "Done. I created hello.txt.",
    ],
}
# 每一轮里假 harness 应该读到的工具调用：(name, arguments)
EXPECTED_CALLS = {
    "anthropic": [
        [("Bash", {"command": "printf 'hello\\n' > /work/hello.txt", "timeout": 120000, "dangerousDisableSandbox": False})],
        [("Edit", {"file_path": "/work/hello.txt", "old_string": 'hello "world"', "new_string": "hello {a: 1}\n\nline2", "replace_all": False})],
        [("Read", {"file_path": "/work/hello.txt", "offset": 0, "limit": 200}), ("Bash", {"command": "cat /work/hello.txt"})],
        [],
    ],
    "responses": [
        [("exec_command", {"cmd": 'echo "hello" > /work/hello.txt', "workdir": "/work", "yield_time_ms": 1000, "tty": False})],
        [("write_stdin", {"session_id": 7, "chars": "line1\nline2", "max_output_tokens": 2000})],
        [("exec_command", {"cmd": "cat hello.txt", "max_output_tokens": 500}), ("view_image", {"path": "/work/plot.png"})],
        [],
    ],
    "chat": [
        [("bash", {"command": "printf 'hello\\n' > hello.txt", "timeout": 30})],
        [("edit", {"path": "hello.txt", "edits": [{"oldText": "hello", "newText": "hello {a: 1}\n\nline2"}]})],
        [("read", {"path": "hello.txt", "offset": 1, "limit": 50}), ("bash", {"command": "cat hello.txt"})],
        [],
    ],
}


class FakeSampler:
    """假的 trio.SamplingClient：每次请求按剧本返回一条回复。

    thinking 保存模型生成的思考和闭合标记，接上剧本里的正文，再用真 tokenizer 编码并加 <|im_end|>。
    script 也可以是一个函数 (第几次请求, prompt 的文本) → 回复，按请求内容决定回什么。
    cut 设成两个字符：回复里每次出现它的地方从中间切开，各段分别编码再拼起来。文本没变，分词变了——
    真的模型就会这样采样（见 test_shim.py 里回放采样 token 的那个测试）。
    """

    def __init__(self, tokenizer, script, model_id=MODEL):
        self.tokenizer, self.script, self.calls = tokenizer, script if callable(script) else list(script), []
        self.model_id = model_id
        self.thinking = THINKING
        self.gate = None  # 设成 asyncio.Event：采样先等它，用来测"首事件比采样先到"
        self.truncated = False  # True：回复没有 <|im_end|>，stop_reason 是 length
        self.cut = None

    async def sample_async(self, prompt, sampling_params):
        text_tokens = []
        for chunk in prompt.chunks:
            text_tokens += self.tokenizer.encode("<|image_pad|>", add_special_tokens=False) if chunk.type == "image" else chunk.tokens
        text = self.script(len(self.calls), self.tokenizer.decode(text_tokens)) if callable(self.script) else self.script[len(self.calls)]
        text = self.thinking + text
        pieces = text.replace(self.cut, self.cut[0] + "\x00" + self.cut[1]).split("\x00") if self.cut else [text]
        tokens = [t for piece in pieces for t in self.tokenizer.encode(piece, add_special_tokens=False)]
        if self.truncated:
            stop_reason = "length"
        else:
            tokens, stop_reason = tokens + [IM_END], "stop"
        if self.gate:
            await self.gate.wait()
        self.calls.append(
            {"prompt": text_tokens, "params": sampling_params, "tokens": tokens}
        )
        return SampleResponse(
            sequences=[
                SampleSequence(
                    tokens=tokens, logprobs=[-0.1] * len(tokens), stop_reason=stop_reason
                )
            ],
            input_tokens=prompt.length,
            output_tokens=len(tokens),
        )


def read_sse(text: str) -> list[tuple[str | None, str]]:
    """SSE 文本 → [(event 名, data)]。注释行（保活）跳过；Chat 的 [DONE] 原样保留。"""
    events = []
    for block in text.split("\n\n"):
        name, data = None, []
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
        if data:
            events.append((name, "\n".join(data)))
    return events


# ---- 假 harness：从 SSE 事件里读出回复，再把回复和工具结果拼成下一轮的请求 ----


def anthropic_reply(events):
    text, calls = "", []
    for _, data in events:
        event = json.loads(data)
        if event["type"] == "content_block_delta":
            delta = event["delta"]
            text += delta.get("text", "")
            if delta["type"] == "input_json_delta":
                calls[-1]["arguments"] += delta["partial_json"]
        elif event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use":
            block = event["content_block"]
            calls.append({"id": block["id"], "name": block["name"], "arguments": ""})
    return {"text": text, "calls": calls}


def anthropic_next(request, reply, results):
    content = [{"type": "text", "text": reply["text"]}] if reply["text"] else []
    content += [
        {"type": "tool_use", "id": c["id"], "name": c["name"], "input": json.loads(c["arguments"])}
        for c in reply["calls"]
    ]
    request["messages"].append({"role": "assistant", "content": content})
    if results:
        # Claude Code 会把 <system-reminder> 塞进带 tool_result 的 user 消息里，前后两种位置都试到
        blocks = [
            {"type": "tool_result", "tool_use_id": c["id"], "content": r}
            for c, r in zip(reply["calls"], results)
        ]
        reminder = {"type": "text", "text": "<system-reminder>Keep going.</system-reminder>"}
        blocks = blocks + [reminder] if len(request["messages"]) % 2 else [reminder] + blocks
        request["messages"].append({"role": "user", "content": blocks})
    return request


def responses_reply(events):
    text, calls = "", []
    for name, data in events:
        if name == "response.output_item.done":
            item = json.loads(data)["item"]
            if item["type"] == "message":
                text += item["content"][0]["text"]
            elif item["type"] == "function_call":
                calls.append(
                    {"id": item["call_id"], "name": item["name"], "arguments": item["arguments"]}
                )
    return {"text": text, "calls": calls}


def responses_next(request, reply, results):
    items = request["input"]
    items.append({"type": "reasoning", "id": f"rs_{len(items)}", "summary": [], "encrypted_content": "gAAA"})
    if reply["text"]:
        items.append(
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": reply["text"]}]}
        )
    items += [
        {"type": "function_call", "call_id": c["id"], "name": c["name"], "arguments": c["arguments"]}
        for c in reply["calls"]
    ]
    items += [
        {"type": "function_call_output", "call_id": c["id"], "output": r}
        for c, r in zip(reply["calls"], results)
    ]
    return request


def chat_reply(events):
    text, calls = "", {}
    for _, data in events:
        if data == "[DONE]":
            continue
        for choice in json.loads(data).get("choices", []):
            delta = choice["delta"]
            text += delta.get("content") or ""
            for tc in delta.get("tool_calls", []):
                call = calls.setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
                call["id"] += tc.get("id") or ""
                call["name"] += tc["function"].get("name") or ""
                call["arguments"] += tc["function"].get("arguments") or ""
    return {"text": text, "calls": [calls[i] for i in sorted(calls)]}


def chat_next(request, reply, results):
    message = {"role": "assistant", "content": reply["text"]}
    if reply["calls"]:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in reply["calls"]
        ]
    request["messages"].append(message)
    request["messages"] += [
        {"role": "tool", "tool_call_id": c["id"], "content": r}
        for c, r in zip(reply["calls"], results)
    ]
    return request


APIS = {
    "anthropic": {"path": "/v1/messages", "reply": anthropic_reply, "next": anthropic_next, "auth": {"x-api-key": "SID"}},
    "responses": {"path": "/v1/responses", "reply": responses_reply, "next": responses_next, "auth": {"authorization": "Bearer SID"}},
    "chat": {"path": "/v1/chat/completions", "reply": chat_reply, "next": chat_next, "auth": {"authorization": "Bearer SID"}},
}


def request_sample(api: str) -> dict:
    return json.loads((REQUESTS / f"{api}.json").read_text())


def fresh(api: str) -> dict:
    """只留样例开头：任务本身和它前面的 system / instructions，去掉旧的那一轮对话。"""
    body = request_sample(api)
    key = "messages" if "messages" in body else "input"
    items = []
    for item in body[key]:
        if item.get("role") == "assistant" or item.get("type") in ("reasoning", "function_call", "function_call_output"):
            break
        items.append(item)
    return body | {key: items}


async def play(client, api: str, sid: str, script: list[str]) -> list[dict]:
    """假 harness 和 shim 走完一段剧本。每一步记下：发出去的请求、收到的 SSE、读出的回复。"""
    spec = APIS[api]
    request = request_sample(api)
    headers = {k: v.replace("SID", sid) for k, v in spec["auth"].items()}
    steps = []
    for i in range(len(script)):
        response = await client.post(spec["path"], json=request, headers=headers)
        assert response.status_code == 200, response.text
        events = read_sse(response.text)
        reply = spec["reply"](events)
        steps.append({"request": request, "sse": response.text, "reply": reply})
        request = spec["next"](request, reply, [f"result of {c['name']}" for c in reply["calls"]])
    return steps


# ---- 假的 PyTRIO 训练端：假的 TrainingClient 和 ServiceClient（train.py 的测试用） ----


async def done(value):
    """真的 *_async 方法第一次 await 拿到的是一个 APIFuture，再 await 一次才是结果；这里直接给一个 await 就到的。"""
    return value


class FakeTrainer:
    """假的 trio.TrainingClient：每次调用都记进 calls。每同步一次权重，就换一个新的 FakeSampler（剧本按步给）。"""

    def __init__(self, tokenizer, scripts, model_id=MODEL):
        self.tokenizer, self.scripts, self.calls, self.samplers = tokenizer, list(scripts), [], []
        self.model_id = model_id

    def get_tokenizer(self):
        return self.tokenizer

    async def save_weights_and_get_sampling_client_async(self):
        self.calls.append(("sync",))
        self.samplers.append(FakeSampler(self.tokenizer, self.scripts[len(self.samplers)], self.model_id))
        return self.samplers[-1]

    async def forward_backward_async(self, data, loss_fn, loss_fn_config=None):
        self.calls.append(("forward_backward", data, loss_fn, loss_fn_config))
        return done(SimpleNamespace(metrics={"loss_sum": 2.0, "loss_mean": 0.5, "token_count": 12}))

    async def optim_step_async(self, params):
        self.calls.append(("optim_step", params.learning_rate, params))
        return done(SimpleNamespace(metrics={"grad_norm": 0.25}))

    async def save_weights_for_sampler_async(self, name):
        self.calls.append(("save_weights", name))
        return done(SimpleNamespace(path=f"trio://checkpoint/{name}"))

    async def save_state_async(self, name):
        self.calls.append(("save_state", name))
        return done(SimpleNamespace(path=f"trio://checkpoint/{name}"))


class FakeService:
    """假的 trio.ServiceClient：不管哪种方式建 trainer，都返回同一个；只记下是怎么建的。"""

    def __init__(self, trainer):
        self.trainer, self.created = trainer, []
        self.created_metadata = []

    async def create_lora_training_client_async(self, base_model, rank=32, *, display_name=None, description=None):
        self.created.append(("lora", base_model, rank))
        self.created_metadata.append((display_name, description))
        return self.trainer

    async def create_training_client_from_state_async(self, path, *, display_name=None, description=None):
        self.created.append(("init", path))
        self.created_metadata.append((display_name, description))
        return self.trainer

    async def create_training_client_from_state_with_optimizer_async(self, path, *, display_name=None, description=None):
        self.created.append(("resume", path))
        self.created_metadata.append((display_name, description))
        return self.trainer


def session(reward: float, tokens: list[int]) -> dict:
    """rollout.run 返回的一条结果（这里只造 trajectory 和 stats 要用的字段）：一次请求，回复的 token 是 tokens。"""
    return {
        "sid": "s",
        "task": "hello",
        "reward": reward,
        "failed": None,
        "eval_seconds": 0.0,
        "requests": [
            {
                "prompt_tokens": [1, 2, 3],
                "response_tokens": tokens,
                "logprobs": [-0.1] * len(tokens),
            }
        ],
    }
