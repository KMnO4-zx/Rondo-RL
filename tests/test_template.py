"""template.py：模型输出 → 工具调用；请求 → prompt token。"""

import copy
import json

import pytest

from pytrio_shim import anthropic, chat, responses, template
from samples import APIS, EXPECTED_CALLS, GENERATION_HEADER, SCRIPT, fresh, request_sample

FRONTENDS = {"anthropic": anthropic, "responses": responses, "chat": chat}


def test_parse_tool_calls():
    text = (
        "Let me write it.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\n/work/a.txt\n</parameter>\n"
        "<parameter=content>\nline1\nline2\n</parameter>\n<parameter=append>\nfalse\n</parameter>\n"
        '<parameter=tags>\n["a", "b"]\n</parameter>\n</function>\n</tool_call>'
    )
    content, calls = template.parse_tool_calls(text)
    assert content == "Let me write it."
    assert calls == [
        {
            "name": "write_file",
            "arguments": {"path": "/work/a.txt", "content": "line1\nline2", "append": False, "tags": ["a", "b"]},
            "raw": text[len("Let me write it.\n\n") :],  # 采样出来的原文，一个字都不动
        }
    ]
    assert template.parse_tool_calls("Just talking, no tools.") == ("Just talking, no tools.", [])


@pytest.mark.parametrize("api", list(APIS))
def test_script_parses_into_the_expected_calls(api):
    for text, expected in zip(SCRIPT[api], EXPECTED_CALLS[api]):
        _, calls = template.parse_tool_calls(text)
        assert [(c["name"], c["arguments"]) for c in calls] == expected


@pytest.mark.parametrize("api", list(APIS))
def test_request_renders_to_a_prompt_ending_in_the_generation_header(api, tokenizer):
    messages, tools = FRONTENDS[api].parse_request(request_sample(api))
    prompt = template.render_prompt(tokenizer, messages, tools)
    assert isinstance(prompt, list) and all(isinstance(t, int) for t in prompt)
    text = tokenizer.decode(prompt)
    assert text.startswith("<|im_start|>system\n# Tools")
    assert text.endswith(GENERATION_HEADER)
    assert template.render_prompt(tokenizer, messages, tools, memo={}) == prompt

    # 样例里原有的那一轮对话不在 memo 里（不是这个 shim 采样出来的）：按解析出的参数渲染在任务之后
    bare = tokenizer.decode(template.render_prompt(tokenizer, *FRONTENDS[api].parse_request(fresh(api))))
    assert text.startswith(bare.removesuffix(GENERATION_HEADER)) and len(text) > len(bare)


def test_billing_header_is_stripped(tokenizer):
    body = request_sample("anthropic")
    messages, tools = anthropic.parse_request(body)
    # system 的第一块是计费头（版本号、哈希每次请求都可能变），剥掉了
    assert messages[0]["content"].startswith("You are a Claude agent, built on Anthropic's Claude Agent SDK.\nCWD: /work")

    # 剥掉之后，计费头变了两次请求的 prompt token 也完全相同
    other = copy.deepcopy(body)
    other["system"][0]["text"] = other["system"][0]["text"].replace("cc_entrypoint=sdk-cli", "cc_entrypoint=cli")
    assert other["system"][0]["text"] != body["system"][0]["text"]
    assert template.render_prompt(tokenizer, messages, tools) == template.render_prompt(
        tokenizer, *anthropic.parse_request(other)
    )


def test_anthropic_request_mapping():
    body = request_sample("anthropic")
    messages, tools = anthropic.parse_request(body)
    # system 三块文字合成一条；tool_use → assistant.tool_calls；tool_result → tool 消息
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert messages[1] == {"role": "user", "content": "Create a file hello.txt in the repository containing exactly one line: hello"}
    assert messages[2]["content"] == "" and messages[2]["tool_calls"] == [
        {"id": "call_4d1f66dbe4754aa18fa7ffc1", "name": "Bash", "arguments": {"command": "printf 'hello\\n' > /work/hello.txt"}}
    ]
    assert messages[3] == {"role": "tool", "content": "(Bash completed with no output)"}
    assert [t["function"]["name"] for t in tools] == ["Bash", "Edit", "Read"]

    # 带 tool_result 的 user 消息里随行的文字（<system-reminder> 之类）也算工具返回，不能算 user 消息：
    # 多一条 user 消息，模板给前面每一轮 assistant 加 <think> 的方式就变了，多轮接不成一条链
    body["messages"][2]["content"].append({"type": "text", "text": "<system-reminder>Keep going.</system-reminder>"})
    messages, _ = anthropic.parse_request(body)
    assert messages[3:5] == [
        {"role": "tool", "content": "(Bash completed with no output)"},
        {"role": "tool", "content": "<system-reminder>Keep going.</system-reminder>"},
    ]


def test_anthropic_tool_error_is_marked():
    body = request_sample("anthropic")
    del body["system"]
    body["messages"] = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "no such file", "is_error": True}, {"type": "tool_result", "tool_use_id": "u", "content": [{"type": "text", "text": "ok"}, {"type": "image", "source": {"data": "..."}}]}]}]
    messages, _ = anthropic.parse_request(body)
    assert messages == [
        {"role": "tool", "content": "[Tool Error] no such file"},
        {"role": "tool", "content": "ok"},
    ]


def test_responses_request_mapping():
    body = request_sample("responses")
    messages, tools = responses.parse_request(body)
    # developer 当 user（一条消息里的两段文字合成一条）；message + function_call 合成一轮；
    # function_call_output → tool 消息
    assert [(m["role"], m.get("tool_calls") is not None) for m in messages] == [
        ("user", False), ("user", False), ("user", False), ("user", False), ("assistant", True), ("tool", False)
    ]
    assert messages[1]["content"].startswith("<skills_instructions>") and "\n<permissions instructions>" in messages[1]["content"]
    assert messages[4]["content"] == body["input"][4]["content"][0]["text"]
    assert messages[4]["tool_calls"] == [
        {"id": "call_3a83a44452a446b8af279467", "name": "exec_command", "arguments": body["input"][5]["arguments"]}
    ]
    assert json.loads(messages[4]["tool_calls"][0]["arguments"]) == {"cmd": 'echo "hello" > /work/hello.txt'}
    assert messages[5] == {
        "role": "tool",
        "content": "Chunk ID: 078949\nWall time: 0.0000 seconds\nProcess exited with code 0\nOriginal token count: 0\nOutput:\n",
    }
    assert [t["function"]["name"] for t in tools] == [
        "exec_command", "write_stdin", "request_user_input", "view_image", "get_goal", "create_goal", "update_goal"
    ]


def test_chat_request_mapping():
    messages, tools = chat.parse_request(request_sample("chat"))
    # 带 tool_calls 的 assistant 消息 content 是 null → ""
    assert messages[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_2de6507a87df490eab661560", "name": "write", "arguments": '{"path":"hello.txt","content":"hello"}'}
        ],
    }
    assert messages[3] == {"role": "tool", "content": "Successfully wrote 5 bytes to hello.txt"}
    assert [t["function"]["name"] for t in tools] == ["read", "bash", "edit", "write"]


def test_text_of():
    assert template.text_of("plain") == "plain"
    assert template.text_of(None) == ""  # 带工具调用的 assistant 消息、没有正文的 tool 消息，pi 和 Codex 的 content 是 null
    assert template.text_of([{"type": "input_text", "text": "a"}, {"type": "input_image", "image_url": "x"}, {"type": "output_text", "text": "b"}]) == "a\nb"


def test_thinking_can_be_disabled(tokenizer):
    prompt = template.render_prompt(tokenizer, [{"role": "user", "content": "hi"}], thinking=False)
    assert tokenizer.decode(prompt).endswith(GENERATION_HEADER + chr(10) + "</" + "think>" + chr(10) * 2)


def test_no_tools_renders_without_the_tools_section(tokenizer):
    prompt = template.render_prompt(tokenizer, [{"role": "user", "content": "hi"}])
    assert tokenizer.decode(prompt) == "<|im_start|>user\nhi<|im_end|>\n" + GENERATION_HEADER


def test_reasoning_effort_is_a_chat_template_option():
    class Tokenizer:
        kwargs = None

        def apply_chat_template(self, messages, **kwargs):
            self.kwargs = kwargs
            return "prompt"

        def encode(self, text, add_special_tokens=False):
            assert text == "prompt" and not add_special_tokens
            return [1, 2]

    tokenizer = Tokenizer()
    assert template.render_prompt(tokenizer, [{"role": "user", "content": "hi"}], reasoning_effort="medium") == [1, 2]
    assert tokenizer.kwargs["reasoning_effort"] == "medium"


def test_responses_namespace_tools_round_trip():
    body = {
        "input": [],
        "tools": [{
            "type": "namespace", "name": "mcp__robot", "description": "robot",
            "tools": [{"type": "function", "name": "init", "description": "init", "parameters": {"type": "object"}}],
        }],
    }
    _, tools = responses.parse_request(body)
    assert tools == [{
        "type": "function",
        "function": {"name": "mcp__robot.init", "description": "init", "parameters": {"type": "object"}},
    }]
    assert responses.tool_namespaces(body) == {"mcp__robot.init": "mcp__robot"}

    events = responses.format_response({
        "id": "r", "created": 0, "input_tokens": 1, "output_tokens": 1, "finish": "stop", "text": "",
        "calls": [{"id": "call_1", "name": "mcp__robot.init", "namespace": "mcp__robot", "arguments": {}}],
    }, "model")
    done = next(event for event in events if event["type"] == "response.output_item.done")
    assert done["item"]["name"] == "init" and done["item"]["namespace"] == "mcp__robot"

    body["input"] = [{
        "type": "function_call", "call_id": "call_1", "namespace": "mcp__robot", "name": "init", "arguments": "{}",
    }]
    messages, _ = responses.parse_request(body)
    assert messages[0]["tool_calls"][0]["name"] == "mcp__robot.init"
