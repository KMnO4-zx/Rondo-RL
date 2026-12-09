"""Anthropic Messages 前端（Claude Code）：POST /v1/messages。"""

import json
import re

from pytrio_shim.template import content_of, text_of

# Claude Code 的 system 第一行是计费头，里面的 cch= 哈希每次请求都变。不剥掉的话，
# 每一轮的 prompt 从第一个 token 就不同，多轮永远接不成一条链。
_BILLING = re.compile(r"^\s*x-anthropic-billing-header:[^\n]*\n?", re.I)

TAIL = ""


def parse_request(body):
    """请求 → (messages, tools)。tool_use → assistant.tool_calls；tool_result → tool 消息。"""
    messages = []
    if body.get("system") is not None:
        messages.append(
            {"role": "system", "content": _BILLING.sub("", text_of(body["system"]))}
        )
    for msg in body["messages"]:
        content = msg["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if msg["role"] == "assistant":
            messages.append(
                {
                    "role": "assistant",
                    "content": "\n".join(b["text"] for b in blocks if b["type"] == "text"),
                    "tool_calls": [
                        {"id": b["id"], "name": b["name"], "arguments": b["input"]}
                        for b in blocks
                        if b["type"] == "tool_use"
                    ],
                }
            )
        elif any(b["type"] == "tool_result" for b in blocks):
            # 工具结果，连同一条消息里随行的文字（<system-reminder> 之类），都算工具返回。
            # 不能算 user 消息：模板只在最后一个 user 消息之后给 assistant 轮次加 <think>，
            # 多一条 user 消息，前面所有轮次的渲染都会变。
            messages += [
                {"role": "tool", "content": _result(b) if b["type"] == "tool_result" else b["text"]}
                for b in blocks
                if b["type"] in ("tool_result", "text")
            ]
        else:
            messages.append({"role": "user", "content": content_of(blocks)})
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema"),
            },
        }
        for t in body.get("tools", [])
        if "input_schema" in t
    ]
    return messages, tools


def _result(block):
    content = content_of(block.get("content") or "")
    if not block.get("is_error"):
        return content
    if isinstance(content, str):
        return f"[Tool Error] {content}"
    return [{"type": "text", "text": "[Tool Error]"}, *content]


def sse(event) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


PING = 'event: ping\ndata: {"type": "ping"}\n\n'


def format_start(reply, model) -> dict:
    """SSE 的第一个事件：采样还没开始就可以发。"""
    return {
        "type": "message_start",
        "message": {
            "id": f"msg_{reply['id']}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": reply["input_tokens"], "output_tokens": 0},
        },
    }


def format_response(reply, model) -> list[dict]:
    """采样结束后回放的其余事件：text 块、每个工具调用一个 tool_use 块、收尾。"""
    events, index = [], 0

    def block(content_block, *deltas):
        nonlocal index
        i, index = index, index + 1
        return [
            {"type": "content_block_start", "index": i, "content_block": content_block},
            *[
                {"type": "content_block_delta", "index": i, "delta": delta}
                for delta in deltas
            ],
            {"type": "content_block_stop", "index": i},
        ]

    if reply["text"]:
        events += block({"type": "text", "text": ""}, {"type": "text_delta", "text": reply["text"]})
    for call in reply["calls"]:
        events += block(
            {"type": "tool_use", "id": call["id"], "name": call["name"], "input": {}},
            {
                "type": "input_json_delta",
                "partial_json": json.dumps(call["arguments"], ensure_ascii=False),
            },
        )
    if not reply["text"] and not reply["calls"]:
        events += block({"type": "text", "text": ""})
    stop_reason = (
        "tool_use" if reply["calls"] else "max_tokens" if reply["finish"] == "length" else "end_turn"
    )
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": reply["output_tokens"]},
        },
        {"type": "message_stop"},
    ]
    return events
