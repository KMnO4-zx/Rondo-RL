"""OpenAI Chat Completions 前端（pi）：POST /v1/chat/completions。"""

import json

from pytrio_shim.template import content_of

TAIL = "data: [DONE]\n\n"


def parse_request(body):
    """请求 → (messages, tools)。保留图文内容块，工具调用拍平。"""
    messages = []
    for m in body["messages"]:
        message = {
            "role": "system" if m["role"] == "developer" else m["role"],
            "content": content_of(m["content"]),
        }
        if m.get("tool_calls"):
            message["tool_calls"] = [
                {"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in m["tool_calls"]
            ]
        content = message["content"]
        if (
            message["role"] == "user"
            and messages
            and messages[-1]["role"] == "tool"
            and isinstance(content, list)
            and content
            and all(part["type"] == "image" for part in content)
        ):
            previous = messages[-1]["content"]
            if isinstance(previous, str):
                previous = [{"type": "text", "text": previous}] if previous else []
            messages[-1]["content"] = previous + content
            continue
        messages.append(message)
    tools = [t for t in body.get("tools", []) if t["type"] == "function"]
    return messages, tools


def sse(chunk) -> str:
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


PING = ": ping\n\n"


def _chunk(reply, model, delta, finish=None) -> dict:
    return {
        "id": f"chatcmpl-{reply['id']}",
        "object": "chat.completion.chunk",
        "created": reply["created"],
        "model": model,
        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
    }


def format_start(reply, model) -> dict:
    """SSE 的第一个事件：采样还没开始就可以发。"""
    return _chunk(reply, model, {"role": "assistant", "content": ""})


def format_response(reply, model) -> list[dict]:
    """采样结束后回放的其余事件：正文、每个工具调用一段、finish_reason、usage。"""
    chunks = []
    if reply["text"]:
        chunks.append(_chunk(reply, model, {"content": reply["text"]}))
    for i, call in enumerate(reply["calls"]):
        chunks.append(
            _chunk(
                reply,
                model,
                {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                            },
                        }
                    ]
                },
            )
        )
    finish = "tool_calls" if reply["calls"] else "length" if reply["finish"] == "length" else "stop"
    chunks.append(_chunk(reply, model, {}, finish))
    chunks.append(
        {
            "id": f"chatcmpl-{reply['id']}",
            "object": "chat.completion.chunk",
            "created": reply["created"],
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": reply["input_tokens"],
                "completion_tokens": reply["output_tokens"],
                "total_tokens": reply["input_tokens"] + reply["output_tokens"],
            },
        }
    )
    return chunks
