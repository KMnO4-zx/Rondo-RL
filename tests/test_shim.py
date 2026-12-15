"""shim 端到端（离线）：请求 → token → 响应三个前端各走一遍、SSE 事件序列、合成流式、session 和轮数上限。"""

import asyncio
import json

import httpx
import pytest
from pytrio.types import SampleResponse, SampleSequence

import pytrio_shim.shim as shim_module
from pytrio_shim import anthropic, chat, responses, template
from pytrio_shim.shim import Shim, create_app
from rondo import trajectory
from samples import APIS, EXPECTED_CALLS, GENERATION_HEADER, MODEL, SCRIPT, THINKING, FakeSampler, play, read_sse, request_sample

SID = "a1b2c3-0000-00-00"


def make(tokenizer, api: str, **kwargs):
    """一个 shim（这个 API 的剧本当 sampler）+ 直连它的 HTTP 客户端。"""
    fake = FakeSampler(tokenizer, SCRIPT[api])
    shim = Shim(fake, tokenizer, model=MODEL, **kwargs)
    shim.open(SID)
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(shim)), base_url="http://shim"
    )
    return shim, fake, client


def post(client, api, body, sid=SID):
    headers = {k: v.replace("SID", sid) for k, v in APIS[api]["auth"].items()}
    return client.post(APIS[api]["path"], json=body, headers=headers)


@pytest.mark.parametrize("api", list(APIS))
async def test_round_trip(api, tokenizer):
    shim, fake, client = make(tokenizer, api)
    async with client:
        steps = await play(client, api, SID, SCRIPT[api])
    requests = shim.close(SID)

    # 假 harness 从 SSE 里读出的回复，正是剧本里的
    for step, expected, answer, request in zip(steps, EXPECTED_CALLS[api], SCRIPT[api], requests):
        read = [(c["name"], json.loads(c["arguments"])) for c in step["reply"]["calls"]]
        assert read == expected
        assert step["reply"]["text"] == template.parse_tool_calls(answer)[0]
        assert request["text"] == THINKING + answer
        assert tokenizer.decode(request["response_tokens"]) == request["text"] + "<|im_end|>"

    # 发给 sampler 的就是渲染出来的 prompt token
    assert [c["prompt"] for c in fake.calls] == [r["prompt_tokens"] for r in requests]
    assert fake.calls[0]["params"].max_tokens == 8192
    assert fake.calls[0]["params"].stop == [248046]  # 遇到 <|im_end|> 停

    # 最要紧的一条：上一轮 prompt + response 是下一轮 prompt 的严格 token 前缀，4 轮都接得上
    assert len(requests) == len(SCRIPT[api])
    for prev, cur in zip(requests, requests[1:]):
        joined = prev["prompt_tokens"] + prev["response_tokens"]
        assert cur["prompt_tokens"][: len(joined)] == joined
    assert requests[-1]["response_tokens"][-1] == 248046
    assert [r["turn"] for r in requests] == [1, 2, 3, 4]
    assert [r["api"] for r in requests] == [api] * 4

    # 长出来的那一截是工具结果和下一轮的生成提示：只做上下文，不算 response
    first = requests[0]
    gap = requests[1]["prompt_tokens"][len(first["prompt_tokens"]) + len(first["response_tokens"]) :]
    assert tokenizer.decode(gap).startswith("\n<|im_start|>user\n<tool_response>")
    assert tokenizer.decode(gap).endswith(GENERATION_HEADER)
    assert len(first["logprobs"]) == len(first["response_tokens"])


@pytest.mark.parametrize("api", list(APIS))
async def test_sse_sequence(api, tokenizer):
    _, _, client = make(tokenizer, api)
    async with client:
        steps = await play(client, api, SID, SCRIPT[api])
    CHECKS[api](steps)


async def test_plain_reply_replays_the_sampled_reasoning_and_its_whitespace(tokenizer):
    shim, fake, client = make(tokenizer, "chat")
    fake.thinking = "\nA brief plan.\n\n</think>\n"
    fake.script = ["Ready.", "Done."]
    async with client:
        steps = await play(client, "chat", SID, fake.script)
    first, second = shim.close(SID)
    assert steps[0]["reply"] == {"text": "Ready.", "calls": []}
    assert first["text"] == fake.thinking + "Ready."
    assert trajectory.linked(first, second)


async def test_thinking_can_be_disabled(tokenizer):
    shim, fake, client = make(tokenizer, "chat", thinking=False)
    fake.thinking = ""
    async with client:
        steps = await play(client, "chat", SID, SCRIPT["chat"])
    requests = shim.close(SID)
    assert [step["reply"]["text"] for step in steps] == [template.parse_tool_calls(answer)[0] for answer in SCRIPT["chat"]]
    assert [request["text"] for request in requests] == SCRIPT["chat"]
    assert tokenizer.decode(requests[0]["prompt_tokens"]).endswith(GENERATION_HEADER + chr(10) + "</" + "think>" + chr(10) * 2)
    assert all(trajectory.linked(previous, current) for previous, current in zip(requests, requests[1:]))


def check_anthropic(steps):
    for step in steps:
        events = read_sse(step["sse"])
        names = [json.loads(d)["type"] for _, d in events]
        reply = step["reply"]
        blocks = (["text"] if reply["text"] else []) + ["tool_use"] * len(reply["calls"]) or ["text"]
        assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"]
        starts = [json.loads(d) for n, d in events if n == "content_block_start"]
        assert [s["index"] for s in starts] == list(range(len(blocks)))
        assert [s["content_block"]["type"] for s in starts] == blocks
        assert names.count("content_block_stop") == len(blocks)
        assert all(n == json.loads(d)["type"] for n, d in events)  # event 名和 data 里的 type 一致
        stop = json.loads(events[-2][1])["delta"]["stop_reason"]
        assert stop == ("tool_use" if reply["calls"] else "end_turn")


def check_responses(steps):
    for step in steps:
        events = read_sse(step["sse"])
        reply = step["reply"]
        done = [json.loads(d)["item"] for n, d in events if n == "response.output_item.done"]
        kinds = (["message"] if reply["text"] else []) + ["function_call"] * len(reply["calls"])
        assert [i["type"] for i in done] == kinds
        indices = [json.loads(d)["output_index"] for n, d in events[1:-1]]
        assert indices == sorted(indices)
        first, last = json.loads(events[0][1]), json.loads(events[-1][1])
        assert events[0][0] == "response.created" and first["response"]["status"] == "in_progress"
        assert events[-1][0] == "response.completed"
        assert last["response"]["status"] == "completed" and last["response"]["output"] == done
        assert last["response"]["usage"]["total_tokens"] == last["response"]["usage"]["input_tokens"] + last["response"]["usage"]["output_tokens"]


def check_chat(steps):
    for step in steps:
        events = read_sse(step["sse"])
        reply = step["reply"]
        assert events[-1][1] == "[DONE]"
        chunks = [json.loads(d) for _, d in events[:-1]]
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        assert finishes == ["tool_calls" if reply["calls"] else "stop"]
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] > 0
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)


CHECKS = {"anthropic": check_anthropic, "responses": check_responses, "chat": check_chat}
FRONTENDS = {"anthropic": anthropic, "responses": responses, "chat": chat}

# 真机上录下来的一种分词（2026-11-27，Codex）：`Line {_repr(` 模型采成 `' {'` + `'_repr'`，规范分词是 `' {_'` + `'repr'`
ODD = (
    "<tool_call>\n<function=exec_command>\n<parameter=cmd>\npython -c 'print(f\"After: Line {line_num}: "
    "{_repr(lines[line_num-1])}\")'\n</parameter>\n</function>\n</tool_call>"
)


def replay(api: str, steps: list[dict], turns: int) -> dict:
    """假 harness 发第 turns + 1 轮请求时的请求体：从样例出发，接上前 turns 轮的回复和工具结果。"""
    request = request_sample(api)
    for step in steps[:turns]:
        request = APIS[api]["next"](request, step["reply"], [f"result of {c['name']}" for c in step["reply"]["calls"]])
    return request


@pytest.mark.parametrize("api", list(APIS))
async def test_sampled_tokens_survive_the_replay_even_when_they_are_not_the_canonical_tokenization(api, tokenizer):
    """模型采样出来的 token 不一定是它那段文本的规范分词（真机上约 4% 的回复如此，整段重新分词的话每次都断一条链）。
    harness 原样回放时，上一轮的 prompt 和 response 用采样时的 token，只有后面新长出来的间隔重新分词。"""
    shim, fake, client = make(tokenizer, api)
    memo = shim.sessions[SID].memo
    fake.cut, fake.script = "{_", [ODD, "Done."]
    async with client:
        steps = await play(client, api, SID, fake.script)
    first, second = shim.close(SID)

    canonical = tokenizer.encode(first["text"], add_special_tokens=False) + [248046]
    assert first["response_tokens"] != canonical and tokenizer.decode(canonical) == tokenizer.decode(first["response_tokens"])

    joined = first["prompt_tokens"] + first["response_tokens"]
    assert second["prompt_tokens"][: len(joined)] == joined  # 接得上
    fresh = template.render_prompt(tokenizer, *FRONTENDS[api].parse_request(replay(api, steps, 1)), memo)
    assert second["prompt_tokens"] != fresh and tokenizer.decode(fresh) == tokenizer.decode(second["prompt_tokens"])


async def test_rewritten_history_is_encoded_afresh_and_breaks_the_chain(tokenizer):
    """harness 改写了历史：这一轮的 prompt 不再以上一轮的内容开头，就整段重新分词，链在这里断开。"""
    shim, _, client = make(tokenizer, "chat")
    session, script = shim.sessions[SID], SCRIPT["chat"][:2]
    async with client:
        steps = await play(client, "chat", SID, script)
        request = replay("chat", steps, 2)
        request["messages"][-2]["content"] = "Actually, let me look again first."  # 上一轮 assistant 说的话被改了
        response = await client.post(APIS["chat"]["path"], json=request, headers={"authorization": f"Bearer {SID}"})
        assert response.status_code == 200
    first, second, third = shim.close(SID)

    assert third["prompt_tokens"] == template.render_prompt(tokenizer, *chat.parse_request(request), session.memo)
    assert third["prompt_tokens"][: len(second["prompt_tokens"]) + len(second["response_tokens"])] != (
        second["prompt_tokens"] + second["response_tokens"]
    )
    assert trajectory.chains([first, second, third]) == [[first, second], [third]]


# 真机上训练之后见到的（2026-11-28，万分之四的回复）：工具调用后面又跟着几个 <|im_start|> 和模型自己编出来的下一轮
STRAY = (
    "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
    "<|im_start|>user\n<|im_start|>first_tool_call"
)


async def test_text_after_a_tool_call_breaks_the_chain_there_and_relinks_next_turn(tokenizer):
    """shim 回给 harness 的永远是先文字后调用。模型把字写在调用后面时，harness 回放的顺序就和采样的不一样，
    链在这里断开。这段历史之后没再变，所以下一轮又接上了：断一次只丢一个衔接处。"""
    shim, fake, client = make(tokenizer, "chat")
    fake.script = [STRAY, *SCRIPT["chat"][2:4]]
    async with client:
        await play(client, "chat", SID, fake.script)
    first, second, third = shim.close(SID)

    assert first["text"] == THINKING + STRAY and len(first["tool_calls"]) == 1
    assert not trajectory.linked(first, second) and trajectory.linked(second, third)
    assert trajectory.chains([first, second, third]) == [[first], [second, third]]


async def test_truncated_reply_ends_with_max_tokens(tokenizer):
    """回复撞上 max_tokens（没有 <|im_end|>，stop_reason 是 length）：话怎么说一半就怎么给。"""
    for api, expect in [("anthropic", "max_tokens"), ("responses", "incomplete"), ("chat", "length")]:
        shim, fake, client = make(tokenizer, api)
        fake.script = ["Done. I created hello."]
        fake.truncated = True
        async with client:
            steps = await play(client, api, SID, fake.script)
        assert steps[0]["reply"] == {"text": "Done. I created hello.", "calls": []}
        assert shim.close(SID)[0]["stop_reason"] == "length"
        events = read_sse(steps[0]["sse"])
        if api == "anthropic":
            assert json.loads(events[-2][1])["delta"]["stop_reason"] == expect
        elif api == "responses":
            assert events[-1][0] == "response.incomplete"
            response = json.loads(events[-1][1])["response"]
            assert response["status"] == expect and response["incomplete_details"]["reason"] == "max_output_tokens"
        else:
            finishes = [c["choices"][0]["finish_reason"] for _, d in events[:-1] for c in [json.loads(d)] if c["choices"] and c["choices"][0]["finish_reason"]]
            assert finishes == [expect]


@pytest.mark.parametrize("api", list(APIS))
async def test_truncated_thinking_keeps_raw_tokens_without_emitting_an_action(api, tokenizer):
    shim, fake, client = make(tokenizer, api)
    fake.thinking = ""
    fake.truncated = True
    fake.script = ["Maybe use <tool_call><function=example></function></tool_call>"]
    async with client:
        [step] = await play(client, api, SID, fake.script)
    [record] = shim.close(SID)
    assert record["text"] == tokenizer.decode(record["response_tokens"]) == fake.script[0]
    assert record["tool_calls"] == [] and record["stop_reason"] == "length"
    assert step["reply"] == {"text": "", "calls": []}


class BudgetSampler:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def sample_async(self, prompt, sampling_params):
        tokens, stop_reason = self.responses[len(self.calls)]
        self.calls.append({"prompt": prompt.to_ints(), "params": sampling_params})
        return SampleResponse(
            sequences=[SampleSequence(
                tokens=tokens,
                logprobs=[-0.1] * len(tokens),
                stop_reason=stop_reason,
            )],
            input_tokens=prompt.length,
            output_tokens=len(tokens),
        )


async def test_reasoning_budget_closes_thinking_and_continues_with_the_remaining_budget(tokenizer):
    prompt = [1, 2, 3]
    reasoning = tokenizer.encode("one two three four", add_special_tokens=False)[:4]
    closing = tokenizer.encode("</think>", add_special_tokens=False)
    answer = tokenizer.encode("\n\nDone.", add_special_tokens=False) + [template.IM_END]
    sampler = BudgetSampler([(reasoning, "length"), (answer, "stop")])
    shim = Shim(sampler, tokenizer, model=MODEL, max_tokens=40, reasoning_budget=4)
    session = shim.open(SID)

    reply = await shim.sample(session, prompt, chat, None)
    [record] = shim.close(SID)

    assert reply["text"] == "Done."
    assert record["reasoning_tokens"] == 4 and record["forced_close"] is True
    assert record["response_tokens"] == reasoning + closing + answer
    assert record["response_train_mask"] == [True] * 4 + [False] + [True] * len(answer)
    assert sampler.calls[0]["params"].max_tokens == 4
    assert sampler.calls[0]["params"].stop == closing + [template.IM_END]
    assert sampler.calls[1]["prompt"] == prompt + reasoning + closing
    assert sampler.calls[1]["params"].max_tokens == 40 - len(reasoning + closing)
    first_sample, second_sample = record["sample_calls"]
    assert first_sample["input_tokens"] == len(prompt)
    assert first_sample["output_tokens"] == len(reasoning)
    assert second_sample["input_tokens"] == len(prompt + reasoning + closing)
    assert second_sample["output_tokens"] == len(answer)

    datum = trajectory.sequence([record], 0.5)
    forced_target = len(prompt + reasoning) - 1
    assert datum.loss_fn_inputs["logprobs"].data[forced_target] == 0.0
    assert datum.loss_fn_inputs["advantages"].data[forced_target] == 0.0
    assert datum.loss_fn_inputs["advantages"].data[forced_target + 1] == 0.5


async def test_reasoning_budget_preserves_a_naturally_sampled_close(tokenizer):
    reasoning = tokenizer.encode("A short plan.</think>", add_special_tokens=False)
    answer = tokenizer.encode("\n\nDone.", add_special_tokens=False) + [template.IM_END]
    sampler = BudgetSampler([(reasoning, "stop"), (answer, "stop")])
    shim = Shim(sampler, tokenizer, model=MODEL, max_tokens=40, reasoning_budget=20)
    session = shim.open(SID)

    await shim.sample(session, [1, 2, 3], chat, None)
    [record] = shim.close(SID)

    assert record["response_tokens"] == reasoning + answer
    assert record["response_tokens"].count(tokenizer.encode("</think>", add_special_tokens=False)[0]) == 1
    assert record["response_train_mask"] == [True] * len(reasoning + answer)
    assert record["reasoning_tokens"] == len(reasoning) - 1
    assert record["forced_close"] is False


async def test_second_sampling_call_uses_only_the_remaining_context(tokenizer):
    reasoning = [2, 3, 4, 5]
    answer = [6, 7, template.IM_END]
    sampler = BudgetSampler([(reasoning, "length"), (answer, "stop")])
    shim = Shim(sampler, tokenizer, model=MODEL, max_tokens=20, reasoning_budget=8, context_window=110)
    session = shim.open(SID)

    await shim.sample(session, [1] * 100, chat, None)

    assert [call["params"].max_tokens for call in sampler.calls] == [8, 5]


async def test_no_second_sampling_call_when_context_is_exhausted(tokenizer):
    sampler = BudgetSampler([([2, 3, 4, 5], "length")])
    shim = Shim(sampler, tokenizer, model=MODEL, max_tokens=20, reasoning_budget=8, context_window=105)
    session = shim.open(SID)

    await shim.sample(session, [1] * 100, chat, None)
    [record] = shim.close(SID)

    assert len(sampler.calls) == 1
    assert sampler.calls[0]["params"].max_tokens == 4
    assert record["stop_reason"] == "length" and record["forced_close"] is True


def test_reasoning_budget_requires_room_for_the_answer(tokenizer):
    with pytest.raises(AssertionError):
        Shim(None, tokenizer, model=MODEL, max_tokens=8192, reasoning_budget=8192)
    with pytest.raises(AssertionError):
        Shim(None, tokenizer, model=MODEL, max_tokens=8192, reasoning_budget=4096, thinking=False)


async def test_turn_limit(tokenizer):
    shim, _, client = make(tokenizer, "chat", max_turns=2)
    async with client:
        await play(client, "chat", SID, SCRIPT["chat"][:2])
        response = await post(client, "chat", request_sample("chat"))
        assert response.status_code == 400 and "turn limit" in response.json()["detail"]
        await post(client, "chat", request_sample("chat"), sid="nobody")  # 别的 session 不受影响


async def test_session_comes_from_the_api_key(tokenizer):
    shim, _, client = make(tokenizer, "anthropic")
    async with client:
        for headers in ({}, {"authorization": "Bearer nobody"}, {"x-api-key": "nobody"}):
            response = await client.post("/v1/messages", json=request_sample("anthropic"), headers=headers)
            assert response.status_code == 401
        # x-api-key（Anthropic SDK）和 Authorization: Bearer 都认
        assert (await post(client, "anthropic", request_sample("anthropic"))).status_code == 200
        assert (await client.post("/v1/messages", json=request_sample("anthropic"), headers={"authorization": f"Bearer {SID}"})).status_code == 200
    assert len(shim.close(SID)) == 2


async def test_guest_mode_registers_unknown_sessions(tokenizer):
    shim, _, client = make(tokenizer, "anthropic", guest=True)
    async with client:
        assert (await post(client, "chat", request_sample("chat"), sid="anyone")).status_code == 200
    assert list(shim.sessions) == [SID, "anyone"]


async def test_auxiliary_endpoints_and_recording(tokenizer):
    shim, _, client = make(tokenizer, "anthropic")
    seen = []
    shim.on_request = seen.append
    async with client:
        await play(client, "anthropic", SID, SCRIPT["anthropic"][:1])
        body = request_sample("anthropic")
        counted = await client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": SID})
        prompt = template.render_prompt(tokenizer, *anthropic.parse_request(body), shim.sessions[SID].memo)
        assert counted.json() == {"input_tokens": len(prompt)}
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == MODEL
        assert (await client.get("/health")).json() == {"status": "ok", "sessions": 1, "requests": 1}
    record = shim.close(SID)[0]
    assert seen == [record]
    assert record["text"] == THINKING + SCRIPT["anthropic"][0] and record["tool_calls"][0]["id"].startswith("call_")
    assert record["seconds"] >= 0


async def test_first_event_goes_out_before_sampling_ends(tokenizer, monkeypatch):
    """合成流式：响应头和首事件不等采样；采样期间靠保活事件吊着；结束后一次回放其余事件。"""
    monkeypatch.setattr(shim_module, "PING_SECONDS", 0.05)
    shim, fake, _ = make(tokenizer, "anthropic")
    gate = asyncio.Event()
    fake.gate = gate
    prompt = template.render_prompt(tokenizer, *anthropic.parse_request(request_sample("anthropic")))
    task = asyncio.create_task(shim.sample(shim.sessions[SID], prompt, anthropic, None))
    stream = shim.stream(anthropic, {"id": "abc", "created": 0, "input_tokens": len(prompt)}, "m", task)

    first = await stream.__anext__()
    assert json.loads(first.split("data: ", 1)[1])["type"] == "message_start"
    assert fake.calls == []  # 采样还卡着
    await asyncio.sleep(0.2)
    assert await stream.__anext__() == anthropic.PING  # 这期间只发保活
    assert fake.calls == []

    gate.set()
    rest = [event async for event in stream]
    types = [json.loads(e.split("data: ", 1)[1])["type"] for e in rest]
    assert types[0] == "content_block_start" and types[-1] == "message_stop"
    assert "ping" not in types
    json.loads(rest[-2].split("data: ", 1)[1])["usage"] == {"output_tokens": len(fake.calls[0]["tokens"])}



def test_codex_compaction_metadata_canonical_body_and_header():
    key = "x-codex-turn-metadata"
    compact = json.dumps({"request_kind": "compaction"})
    normal = json.dumps({"request_kind": "normal"})
    assert responses.is_compaction_request({"client_metadata": {key: compact}}, {})
    assert responses.is_compaction_request({}, {key: compact})
    assert responses.is_compaction_request({"client_metadata": {key: "not json"}}, {key: compact})
    assert not responses.is_compaction_request({"client_metadata": {key: normal}}, {key: compact})
    assert not responses.is_compaction_request({"client_metadata": {key: normal}}, {})
    assert not responses.is_compaction_request({}, {})


async def test_compaction_is_masked_segmented_and_limited(tokenizer):
    shim, fake, client = make(tokenizer, "responses", max_compactions=1)
    fake.script = ["First decision.", "A compact summary.", "Second decision."]
    compact = request_sample("responses")
    compact["client_metadata"] = {
        "x-codex-turn-metadata": json.dumps({"request_kind": "compaction"})
    }
    async with client:
        assert (await post(client, "responses", request_sample("responses"))).status_code == 200
        assert (await post(client, "responses", compact)).status_code == 200
        assert (await post(client, "responses", request_sample("responses"))).status_code == 200
        blocked = await post(client, "responses", compact)
        assert blocked.status_code == 400 and "compaction limit" in blocked.json()["detail"]
        assert (await post(client, "responses", request_sample("responses"))).status_code == 400

    state = shim.sessions[SID]
    assert (state.decision_turns, state.compactions, state.blocked_compactions) == (2, 1, 1)
    assert state.compaction_limited is True
    assert len(fake.calls) == 3
    requests = shim.close(SID)
    assert [r["turn"] for r in requests] == [1, 2, 3]
    assert [r["decision_turn_id"] for r in requests] == [1, None, 2]
    assert [r["is_compaction"] for r in requests] == [False, True, False]
    assert [r["compaction_index"] for r in requests] == [0, 1, 1]
    assert [r["context_segment_id"] for r in requests] == [0, 0, 1]
    assert not any(requests[1]["response_train_mask"])
    assert all(requests[0]["response_train_mask"]) and all(requests[2]["response_train_mask"])
    assert requests[1]["tool_calls"] == []


async def test_zero_compactions_rejects_the_first_summary_without_sampling(tokenizer):
    shim, fake, client = make(tokenizer, "responses", max_compactions=0)
    compact = request_sample("responses")
    compact["client_metadata"] = {
        "x-codex-turn-metadata": json.dumps({"request_kind": "compaction"})
    }
    async with client:
        response = await post(client, "responses", compact)
        assert response.status_code == 400
    assert fake.calls == [] and shim.close(SID) == []


def test_neso_sampling_parameters(tokenizer):
    shim = Shim(
        None, tokenizer, model=MODEL, top_p=0.95, top_k=20,
        stop_token_ids=[248044], reasoning_effort="medium",
    )
    assert shim.params.top_p == 0.95 and shim.params.top_k == 20
    assert shim.params.stop == [248046, 248044]
    assert shim.reasoning_effort == "medium"
