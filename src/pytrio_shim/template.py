"""Qwen3.5 的 chat template：对话 → prompt 的 token ids；模型输出 → 工具调用。"""

import json
import re

IM_END = 248046  # <|im_end|>，一条回复到此为止

_CALL = re.compile(r"<tool_call>\s*<function=(.*?)>\s*(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=(.*?)>\s*(.*?)\s*</parameter>", re.S)


def text_of(content) -> str:
    """字符串、内容块列表或 null → 纯文本。只取文字块（text / input_text / output_text），图片丢弃。
    带工具调用的 assistant 消息、没有正文的 tool 消息，content 常常是 null（pi、Codex 都这么发）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(
        p["text"] for p in content if p.get("type") in ("text", "input_text", "output_text")
    )


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """模型输出 → (工具调用之外的话, 工具调用列表)。

    每个调用是一个 dict：name、arguments（JSON 值，发给 harness 用）、raw（采样出来的原文，
    harness 回放这次调用时原样放回 prompt，见 render_prompt）。
    """
    calls = []
    for call in _CALL.finditer(text):
        params = dict(_PARAM.findall(call.group(2)))
        calls.append(
            {
                "name": call.group(1),
                "arguments": {k: _json(v) for k, v in params.items()},
                "raw": call.group(0),
            }
        )
    return _CALL.sub("", text).strip(), calls


def _json(value: str):
    """参数值是 JSON 就按 JSON 解析（数字、布尔、对象……），不是就当字符串。"""
    try:
        return json.loads(value)
    except ValueError:
        return value


def render_prompt(tokenizer, messages, tools=(), memo=None, last=None) -> list[int]:
    """这一轮请求 → prompt 的 token ids，结尾是 <think>\\n\\n</think>\\n\\n，模型从这里接着写。

    memo：工具调用 id → 采样时的原文（parse_tool_calls 的 raw）。harness 回放上一轮的工具调用时，
    原文原样放回，于是上一轮 prompt + response 的文本正好是这一轮 prompt 的开头。

    last：这个 session 上一轮的请求记录。上一轮的内容确实原样留在这一轮 prompt 的开头时，这一段的 token
    直接用采样时的，不重新分词，只给后面新长出来的间隔（工具结果、这一轮的生成提示）分词。
    模型采样出来的 token 不一定是它那段文本的规范分词（`{_repr` 采成 `' {'` + `'_repr'` 还是 `' {_'` + `'repr'`，
    它说了算），整段重新分词就对不上采样的 token，而 trajectory.py 靠"上一轮 prompt + response 是这一轮
    prompt 的严格 token 前缀"把多轮接成一条训练序列。harness 改写了历史（压缩、改内容）时前缀对不上，
    照常整段分词，链在那里断开。
    """
    memo = memo or {}
    rendered = []
    for message in messages:
        message = dict(message)
        if message["role"] == "assistant":
            message["reasoning_content"] = ""  # 不让模板去 content 里找 <think>
            message["content"] = message["content"] or ""
            calls = message.pop("tool_calls", [])
            if calls and all(c["id"] in memo for c in calls):
                text = f"{message['content']}\n\n" if message["content"].strip() else ""
                message["content"] = text + "\n".join(memo[c["id"]] for c in calls)
            elif calls:  # memo 里没有（不是这个 shim 采样出来的调用）：按解析出的参数渲染
                message["tool_calls"] = [
                    {"function": {"name": c["name"], "arguments": _mapping(c["arguments"])}}
                    for c in calls
                ]
        rendered.append(message)
    text = tokenizer.apply_chat_template(
        rendered, tools=list(tools), add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    if last:
        head = tokenizer.decode(last["prompt_tokens"] + last["response_tokens"])
        if text.startswith(head):
            return last["prompt_tokens"] + last["response_tokens"] + tokenizer.encode(
                text[len(head) :], add_special_tokens=False
            )
    return tokenizer.encode(text, add_special_tokens=False)


def _mapping(arguments):
    return json.loads(arguments) if isinstance(arguments, str) else arguments
