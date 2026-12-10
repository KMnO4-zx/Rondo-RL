"""Qwen3.5 的 chat template：对话 → prompt 的 token ids；模型输出 → 工具调用。"""

import json
import re
from hashlib import sha256
from uuid import uuid4

IM_END = 248046  # <|im_end|>，一条回复到此为止

_CALL = re.compile(r"<tool_call>\s*<function=(.*?)>\s*(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=(.*?)>\s*(.*?)\s*</parameter>", re.S)


def text_of(content) -> str:
    """字符串、内容块列表或 null → 纯文本；图文消息由 content_of 保留图片。
    带工具调用的 assistant 消息、没有正文的 tool 消息，content 常常是 null（pi、Codex 都这么发）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(
        p if isinstance(p, str) else p["text"]
        for p in content
        if isinstance(p, str) or p.get("type") in ("text", "input_text", "output_text")
    )


def _image_content(part) -> bool:
    if not isinstance(part, dict) or part.get("type") not in ("image", "image_url", "input_image"):
        return False
    source = part.get("source")
    return not isinstance(source, dict) or source.get("type") == "base64"


def content_of(content):
    """API 内容块 → Qwen 模板内容；保留图片及其与文字的相对顺序。"""
    if content is None or isinstance(content, str):
        return content or ""
    if not any(_image_content(part) for part in content):
        return text_of(content)
    blocks = []
    for part in content:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
            continue
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            blocks.append({"type": "text", "text": part["text"]})
            continue
        if not _image_content(part):
            continue
        source = part.get("source")
        if isinstance(source, dict):
            value = f"data:{source['media_type']};base64,{source['data']}"
        elif part.get("data") is not None:
            mime = part.get("mimeType", part.get("mime_type", "image/png"))
            value = f"data:{mime};base64,{part['data']}"
        else:
            value = part.get("image_url", part.get("image"))
            if isinstance(value, dict):
                value = value["url"]
        blocks.append({"type": "image", "image": value})
    return blocks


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


def text_turn_key(history, tools, content):
    """纯文本回复没有工具调用 ID，用原请求历史和回复正文定位这一轮。"""
    data = json.dumps([history, tools, content], sort_keys=True, ensure_ascii=False)
    return sha256(data.encode()).hexdigest()


def render_prompt(tokenizer, messages, tools=(), memo=None, last=None, thinking=True, reasoning_effort=None) -> list[int]:
    """这一轮请求 → prompt 的 token ids；thinking 控制是否开启 Qwen 思考。

    开启时结尾是 <think>\\n，Qwen 从这里开始思考。

    memo 保存每轮的思考前缀和每次工具调用原文。harness 只回传公开回复，重建模型上下文时补回思考。

    last：这个 session 上一轮的请求记录。上一轮的内容确实原样留在这一轮 prompt 的开头时，这一段的 token
    直接用采样时的，不重新分词，只给后面新长出来的间隔（工具结果、这一轮的生成提示）分词。
    模型采样出来的 token 不一定是它那段文本的规范分词（`{_repr` 采成 `' {'` + `'_repr'` 还是 `' {_'` + `'repr'`，
    它说了算），整段重新分词就对不上采样的 token，而 trajectory.py 靠"上一轮 prompt + response 是这一轮
    prompt 的严格 token 前缀"把多轮接成一条训练序列。harness 改写了历史（压缩、改内容）时前缀对不上，
    照常整段分词，链在那里断开。
    """
    memo = memo or {}
    rendered = []
    prefixes = {}
    for index, message in enumerate(messages):
        message = dict(message)
        if message["role"] == "assistant":
            message["reasoning_content"] = ""
            message["content"] = message["content"] or ""
            calls = message.pop("tool_calls", [])
            key = calls[0]["id"] if calls else text_turn_key(messages[:index], tools, message["content"])
            if key in memo and all(c["id"] in memo for c in calls):
                if thinking:
                    # 模板会 trim reasoning，并强制在闭合标签前后加换行。用临时标记保留采样的原始空白；
                    # 有新 user 消息时 Qwen 模板会省略旧思考，相应标记也不会出现在渲染结果里。
                    marker = uuid4().hex
                    message["reasoning_content"] = marker
                    prefixes[marker + "\n</think>\n\n"] = memo[key][0]
                if calls:
                    text = f"{message['content']}\n\n" if message["content"].strip() else ""
                    message["content"] = text + "\n".join(memo[c["id"]][1] for c in calls)
            elif calls:
                message["tool_calls"] = [
                    {"function": {"name": c["name"], "arguments": _mapping(c["arguments"])}}
                    for c in calls
                ]
        rendered.append(message)
    effort = {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}
    text = tokenizer.apply_chat_template(
        rendered, tools=list(tools), add_generation_prompt=True, enable_thinking=thinking, tokenize=False, **effort
    )
    for marker, prefix in prefixes.items():
        text = text.replace(marker, prefix, 1)
    if last:
        head = tokenizer.decode(last["prompt_tokens"] + last["response_tokens"])
        if text.startswith(head):
            return last["prompt_tokens"] + last["response_tokens"] + tokenizer.encode(
                text[len(head) :], add_special_tokens=False
            )
    return tokenizer.encode(text, add_special_tokens=False)


def _mapping(arguments):
    return json.loads(arguments) if isinstance(arguments, str) else arguments
