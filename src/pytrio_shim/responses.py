"""OpenAI Responses 前端（Codex）：POST /v1/responses。"""

import json

from pytrio_shim.template import content_of

TAIL = ""


def is_compaction_request(body: dict, headers) -> bool:
    """读取 Codex 显式标记的请求类型；body 中的 metadata 优先于 HTTP header。"""
    key = "x-codex-turn-metadata"
    client_metadata = body.get("client_metadata")
    values = (client_metadata.get(key) if isinstance(client_metadata, dict) else None, headers.get(key))
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            metadata = json.loads(value)
        except ValueError:
            continue
        if isinstance(metadata, dict) and "request_kind" in metadata:
            return metadata["request_kind"] == "compaction"
    return False


def tool_namespaces(body: dict) -> dict[str, str]:
    return {
        f"{tool['name']}.{nested['name']}": tool["name"]
        for tool in body.get("tools", []) if tool["type"] == "namespace"
        for nested in tool["tools"]
    }


def parse_request(body):
    """请求 → (messages, tools)。input 里的 message / function_call / function_call_output 各归各位；
    reasoning 项丢弃。"""
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    items = body["input"]
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for item in items:
        kind = item["type"]
        if kind == "message":
            # developer / system 消息在模板里只能放开头，一律当 user 消息
            role = "user" if item["role"] in ("developer", "system") else item["role"]
            text = content_of(item["content"])
            if text or role != "assistant":
                messages.append({"role": role, "content": text})
        elif kind == "function_call":
            name = item["name"]
            if namespace := item.get("namespace"):
                name = f"{namespace}.{name}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": item["call_id"],
                            "name": name,
                            "arguments": item["arguments"],
                        }
                    ],
                }
            )
        elif kind == "function_call_output":
            messages.append({"role": "tool", "content": content_of(item["output"])})
    tools = []
    for tool in body.get("tools", []):
        if tool["type"] == "function":
            functions = [(tool["name"], tool)]
        elif tool["type"] == "namespace":
            functions = [(f"{tool['name']}.{nested['name']}", nested) for nested in tool["tools"]]
        else:
            continue
        for name, function in functions:
            tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters"),
                },
            })
    return merge_turns(messages), tools


def merge_turns(messages) -> list[dict]:
    """Responses 的历史把模型一轮拆成多项：一段话一个 message，每个工具调用一个 function_call。
    紧挨着的 assistant 项（中间没有工具结果）都属于同一轮，合成一条 assistant 消息。"""
    merged = []
    for m in messages:
        prev = merged[-1] if merged and merged[-1]["role"] == "assistant" else None
        if prev and m["role"] == "assistant":
            prev["tool_calls"] = prev.get("tool_calls", []) + m.get("tool_calls", [])
        else:
            merged.append(m)
    return merged


def sse(event) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


PING = ": ping\n\n"


def format_start(reply, model) -> dict:
    """SSE 的第一个事件：采样还没开始就可以发。"""
    return {"type": "response.created", "response": _response(reply, model, [], "in_progress")}


def format_response(reply, model) -> list[dict]:
    """采样结束后回放的其余事件：一段话（一个 message 项）、每个工具调用一个 function_call 项、收尾。"""
    output, events = [], []

    def added(item):
        events.append({"type": "response.output_item.added", "output_index": len(output), "item": item})

    def done(item):
        events.append({"type": "response.output_item.done", "output_index": len(output), "item": item})
        output.append(item)

    if reply["text"]:
        i = len(output)
        message = {"type": "message", "id": f"msg_{reply['id']}", "role": "assistant", "status": "in_progress", "content": []}
        part = {"type": "output_text", "text": reply["text"], "annotations": []}
        added(message)
        events += [
            {"type": "response.content_part.added", "output_index": i, "content_index": 0, "item_id": message["id"],
             "part": {"type": "output_text", "text": "", "annotations": []}},
            {"type": "response.output_text.delta", "output_index": i, "content_index": 0, "item_id": message["id"], "delta": reply["text"]},
            {"type": "response.output_text.done", "output_index": i, "content_index": 0, "item_id": message["id"], "text": reply["text"]},
            {"type": "response.content_part.done", "output_index": i, "content_index": 0, "item_id": message["id"], "part": part},
        ]
        done({**message, "status": "completed", "content": [part]})
    for call in reply["calls"]:
        i = len(output)
        arguments = json.dumps(call["arguments"], ensure_ascii=False)
        namespace = call.get("namespace")
        name = call["name"].removeprefix(f"{namespace}.") if namespace else call["name"]
        item = {"type": "function_call", "id": f"fc_{call['id']}", "call_id": call["id"], "name": name, "arguments": "", "status": "in_progress"}
        if namespace:
            item["namespace"] = namespace
        added(item)
        events += [
            {"type": "response.function_call_arguments.delta", "output_index": i, "item_id": item["id"], "delta": arguments},
            {"type": "response.function_call_arguments.done", "output_index": i, "item_id": item["id"], "arguments": arguments},
        ]
        done({**item, "arguments": arguments, "status": "completed"})
    status = "incomplete" if reply["finish"] == "length" else "completed"
    events.append({"type": f"response.{status}", "response": _response(reply, model, output, status)})
    return events


def _response(reply, model, output, status):
    usage = None
    if status != "in_progress":
        usage = {
            "input_tokens": reply["input_tokens"],
            "output_tokens": reply["output_tokens"],
            "total_tokens": reply["input_tokens"] + reply["output_tokens"],
        }
    return {
        "id": f"resp_{reply['id']}",
        "object": "response",
        "created_at": reply["created"],
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "model": model,
        "output": output,
        "usage": usage,
    }
