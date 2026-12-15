"""shim：把 PyTRIO 上的模型变成三种 API 的端点。

一个请求的路：前端 parse_request → render_prompt → PyTRIO sample_async → 前端 format_*（合成流式 SSE）。
每次请求的 prompt / response 的 token 和 logprobs 记在 Session 里，rollout 结束后交给 trajectory.py。
"""

import asyncio
import threading
import time
from dataclasses import dataclass, field
from uuid import uuid4

import pytrio as trio
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from pytrio_shim import anthropic, chat, multimodal, responses, template

FRONTENDS = {"/v1/messages": anthropic, "/v1/responses": responses, "/v1/chat/completions": chat}
SSE_HEADERS = {"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
PING_SECONDS = 15  # 采样期间每隔这么久发一个保活事件，harness 不会以为连接死了


@dataclass
class Session:
    """一次 rollout 里的一个 session（一个 harness 进程）。"""

    id: str
    requests: list[dict] = field(default_factory=list)  # 每次模型请求一条
    memo: dict[str, tuple[str, str]] = field(default_factory=dict)  # 回放键 → (思考前缀, 工具调用原文)
    limited: bool = False  # 被 max_turns 拦下过。rollout 靠它认出"撞上轮数上限"，不看 harness 的退出码
    decision_turns: int = 0  # compaction 不算机器人决策轮
    compactions: int = 0
    context_segment: int = 0
    blocked_compactions: int = 0
    compaction_limited: bool = False
    stagnated: bool = False
    before_request: object = None  # Neso：下一决策前登记 turn、封存上一轮 progress


@dataclass
class Generation:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    train_mask: list[bool]
    reasoning_tokens: int | None = None
    forced_close: bool = False
    samples: list[dict] = field(default_factory=list)  # 实际 PyTRIO 采样调用；思考预算可能产生两次


@dataclass
class Shim:
    sampler: object  # trio.SamplingClient；train.py 每一步换成带最新权重的
    tokenizer: object
    model: str  # PyTRIO 上的模型名
    max_tokens: int = 8192
    context_window: int | None = None  # 单次采样 prompt + 输出的总 token 上限；None 不在本地限长
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop_token_ids: list[int] | None = None
    reasoning_effort: str | None = None
    max_turns: int = 50  # 每个 session 最多请求这么多次（含 compaction）
    max_compactions: int | None = None  # 允许的摘要生成次数；0 禁止，None 不限制
    thinking: bool = True  # Qwen chat template 是否开启思考
    reasoning_budget: int | None = None  # 思考 token 上限；None 表示单次采样，不主动闭合
    image_processor: object = None  # 默认按 tokenizer 的基座模型懒加载；测试可注入
    guest: bool = False  # 单独运行时用：没登记过的 session 也接待
    keep_requests: bool = False  # 把请求体也记进 Session（占内存；只 rollout 看轨迹时用）
    sessions: dict[str, Session] = field(default_factory=dict)
    on_request: object = None  # 可选：每次请求结束时调用它，传入这条记录

    def __post_init__(self):
        self.params = trio.SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            stop=[template.IM_END, *(self.stop_token_ids or [])],
        )
        self.images = multimodal.ImageEncoder(self.tokenizer, self.image_processor)
        self.think_end = None
        if self.reasoning_budget is not None:
            assert type(self.reasoning_budget) is int and 0 < self.reasoning_budget < self.max_tokens
            assert self.thinking, "reasoning_budget requires thinking=True"
            marker = self.tokenizer.encode("</think>", add_special_tokens=False)
            assert len(marker) == 1
            self.think_end = marker[0]

    def open(self, sid: str) -> Session:
        self.sessions[sid] = Session(sid)
        return self.sessions[sid]

    def close(self, sid: str) -> list[dict]:
        """session 结束：取走它的请求记录。"""
        return self.sessions.pop(sid).requests

    def session(self, request: Request) -> Session:
        """API key 就是 session id：x-api-key（Anthropic SDK）或 Authorization: Bearer（OpenAI 风格）。"""
        sid = request.headers.get("x-api-key") or request.headers.get(
            "authorization", ""
        ).removeprefix("Bearer ")
        if self.guest:
            return self.sessions.setdefault(sid, Session(sid))
        if sid not in self.sessions:
            raise HTTPException(401, f"unknown session {sid!r}")
        return self.sessions[sid]

    async def sample_once(self, prompt: multimodal.RenderedPrompt, params) -> object:
        response = await self.sampler.sample_async(
            prompt.model_input, sampling_params=params
        )
        assert response.input_tokens == len(prompt), (
            f"prompt length mismatch: local={len(prompt)}, remote={response.input_tokens}"
        )
        return response.sequences[0]

    async def sample_call(self, prompt: multimodal.RenderedPrompt, params) -> tuple[object, dict]:
        started = time.time()
        sequence = await self.sample_once(prompt, params)
        return sequence, {
            "input_tokens": len(prompt),
            "output_tokens": len(sequence.tokens),
            "seconds": round(time.time() - started, 2),
            "stop_reason": sequence.stop_reason,
        }

    async def generate(self, prompt: multimodal.RenderedPrompt) -> Generation:
        if self.reasoning_budget is None:
            params = self.params
            if self.context_window is not None:
                available = self.context_window - len(prompt)
                params = params.model_copy(update={"max_tokens": min(params.max_tokens, available)})
            assert params.max_tokens > 0, "prompt leaves no generation budget"
            seq, sample = await self.sample_call(prompt, params)
            return Generation(
                list(seq.tokens), list(seq.logprobs), seq.stop_reason, [True] * len(seq.tokens), samples=[sample]
            )
        samples = []
        first_budget = self.reasoning_budget
        if self.context_window is not None:
            # 思考达到上限时还要补一个 </think>，不能占满全部剩余上下文。
            first_budget = min(first_budget, self.context_window - len(prompt) - 1)
        assert first_budget > 0, "prompt leaves no generation budget"
        first_params = self.params.model_copy(
            update={
                "max_tokens": first_budget,
                "stop": [self.think_end, template.IM_END],
            }
        )
        first, sample = await self.sample_call(prompt, first_params)
        samples.append(sample)
        tokens, logprobs = list(first.tokens), list(first.logprobs)
        close = tokens.index(self.think_end) if self.think_end in tokens else None
        reasoning_tokens = close if close is not None else len(tokens)
        if close is not None:
            tokens = tokens[: close + 1]
            logprobs = logprobs[: close + 1]
        elif first.stop_reason == "stop" and tokens and tokens[-1] == template.IM_END:
            return Generation(
                tokens, logprobs, first.stop_reason, [True] * len(tokens), reasoning_tokens, samples=samples
            )

        train_mask = [True] * len(tokens)
        forced_close = False
        if close is None:
            tokens.append(self.think_end)
            logprobs.append(0.0)
            train_mask.append(False)
            forced_close = first.stop_reason == "length"

        remaining = self.max_tokens - len(tokens)
        if self.context_window is not None:
            remaining = min(remaining, self.context_window - len(prompt) - len(tokens))
        if remaining <= 0:
            return Generation(tokens, logprobs, "length", train_mask, reasoning_tokens, forced_close, samples)
        second_params = self.params.model_copy(update={"max_tokens": remaining})
        second, sample = await self.sample_call(prompt.extend(tokens), second_params)
        samples.append(sample)
        return Generation(
            tokens + list(second.tokens),
            logprobs + list(second.logprobs),
            second.stop_reason,
            train_mask + [True] * len(second.tokens),
            reasoning_tokens,
            forced_close,
            samples,
        )

    async def sample(self, session: Session, prompt, api, body: dict, is_compaction: bool = False) -> dict:
        """PyTRIO 采样 → 这条请求的回复；同时把 prompt / response 的 token 和 logprobs 记下来。"""
        if isinstance(prompt, list):
            prompt = multimodal.RenderedPrompt.text(prompt)
        start = time.time()
        generated = await self.generate(prompt)
        text = self.tokenizer.decode(generated.tokens).split("<|im_end|>")[0]
        if self.thinking:
            # prompt 已提供 <think>。在闭合前截断时，整段都是思考，里面的工具示例也不应执行。
            thought, closing, answer = text.partition("</think>")
            prefix = thought + closing + answer[:len(answer) - len(answer.lstrip())]
        else:
            prefix, answer = "", text
        content, calls = template.parse_tool_calls(answer)
        if is_compaction:
            calls = []
        namespaces = responses.tool_namespaces(body) if api is responses and body is not None else {}
        for call in calls:
            if namespace := namespaces.get(call["name"]):
                call["namespace"] = namespace
            call["id"] = f"call_{uuid4().hex[:24]}"
            session.memo[call["id"]] = (prefix, call["raw"])
        if not calls and body is not None:
            messages, tools = api.parse_request(body)
            session.memo[template.text_turn_key(messages, tools, content)] = (prefix, "")
        session.requests.append(
            {
                "api": api.__name__.rsplit(".", 1)[-1],
                "turn": len(session.requests) + 1,
                "decision_turn_id": None if is_compaction else session.decision_turns + 1,
                "is_compaction": is_compaction,
                "compaction_index": session.compactions + 1 if is_compaction else session.compactions,
                "context_segment_id": session.context_segment,
                "prompt_tokens": prompt.tokens,
                "prompt_length": len(prompt),
                "response_tokens": generated.tokens,
                "response_train_mask": [False] * len(generated.tokens) if is_compaction else generated.train_mask,
                "logprobs": generated.logprobs,
                "stop_reason": generated.stop_reason,
                "sample_calls": generated.samples,
                "reasoning_tokens": generated.reasoning_tokens,
                "forced_close": generated.forced_close,
                "text": text,
                "tool_calls": calls,
                "seconds": round(time.time() - start, 2),
            }
            | ({"prompt_layout": prompt.layout} if prompt.has_images else {})
            | ({"body": body} if self.keep_requests else {})
        )
        if is_compaction:
            session.compactions += 1
            session.context_segment += 1
        else:
            session.decision_turns += 1
        if self.on_request:
            self.on_request(session.requests[-1])
        return {
            "text": content,
            "calls": calls,
            "output_tokens": len(generated.tokens),
            "finish": "stop" if generated.stop_reason == "stop" else "length",
        }

    async def handle(self, api, request: Request) -> StreamingResponse:
        session = self.session(request)
        body = await request.json()
        if session.compaction_limited:
            raise HTTPException(400, f"session {session.id} reached the compaction limit")
        if len(session.requests) >= self.max_turns:
            session.limited = True
            raise HTTPException(
                400, f"session {session.id} reached the turn limit ({self.max_turns})"
            )
        is_compaction = api is responses and responses.is_compaction_request(body, request.headers)
        if is_compaction and self.max_compactions is not None and session.compactions >= self.max_compactions:
            session.compaction_limited = True
            session.blocked_compactions += 1
            raise HTTPException(
                400, f"session {session.id} reached the compaction limit ({self.max_compactions})"
            )
        if session.before_request is not None:
            result = session.before_request(is_compaction)
            if asyncio.iscoroutine(result):
                await result
        # 上一轮采样出来的 token 原样留在这一轮 prompt 的开头（harness 没改写历史的话），见 render_prompt
        messages, tools = api.parse_request(body)
        prompt = multimodal.render_input(
            self.tokenizer,
            self.images,
            messages,
            tools,
            session.memo,
            session.requests[-1] if session.requests else None,
            thinking=self.thinking,
            reasoning_effort=(body.get("reasoning") or {}).get("effort") or self.reasoning_effort,
        )
        reply = {
            "id": uuid4().hex[:24],
            "created": int(time.time()),
            "input_tokens": len(prompt),
        }
        task = asyncio.create_task(self.sample(session, prompt, api, body, is_compaction))
        return StreamingResponse(
            self.stream(api, reply, body["model"], task),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @staticmethod
    async def stream(api, reply: dict, model: str, task) -> None:
        """合成流式：响应头和首事件立刻发出去保活，采样结束后一次性回放其余事件。"""
        yield api.sse(api.format_start(reply, model))
        while not task.done():
            _, pending = await asyncio.wait({task}, timeout=PING_SECONDS)
            if pending:
                yield api.PING
        reply.update(await task)
        for event in api.format_response(reply, model):
            yield api.sse(event)
        if api.TAIL:
            yield api.TAIL


def create_app(shim: Shim) -> FastAPI:
    app = FastAPI(title="pytrio_shim")

    def route(frontend):
        async def handler(request: Request):
            return await shim.handle(frontend, request)

        return handler

    for path, frontend in FRONTENDS.items():
        app.post(path)(route(frontend))

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        # Claude Code 用它判断该不该压缩上下文。用的就是模型自己的 tokenizer，数出来是准的。
        session = shim.session(request)
        body = await request.json()
        messages, tools = anthropic.parse_request(body)
        prompt = multimodal.render_input(
            shim.tokenizer,
            shim.images,
            messages,
            tools,
            session.memo,
            thinking=shim.thinking,
            reasoning_effort=(body.get("reasoning") or {}).get("effort") or shim.reasoning_effort,
        )  # 只数个数：整段按规范分词数，不走回放采样 token 的那条路
        return {"input_tokens": len(prompt)}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": shim.model, "object": "model", "type": "model", "owned_by": "pytrio"}],
            "has_more": False,
        }

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "sessions": len(shim.sessions),
            "requests": sum(len(s.requests) for s in shim.sessions.values()),
        }

    return app


def serve(shim: Shim, port: int = 9000) -> uvicorn.Server:
    """在后台线程里启动 shim（和训练循环不在一个事件循环里）。端口被占时 uvicorn 报错后退出。"""
    config = uvicorn.Config(create_app(shim), host="0.0.0.0", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(
        target=server.run, kwargs={"sockets": [config.bind_socket()]}, daemon=True
    ).start()
    while not server.started:
        time.sleep(0.05)
    return server
