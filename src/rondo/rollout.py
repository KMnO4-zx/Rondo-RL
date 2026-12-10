"""并发跑一组 session：开容器、跑 harness、评分，把轨迹和结果写进 runs/<时间>/step-XXXX/。

    python -m rondo.rollout examples/smoke/config.yaml [--harness codex] [--sessions 1] [--checkpoint <URI>] [--port 9000]

只 rollout、不训练。训练时 rondo.train 每一步调一次 run()。
"""

import argparse
import asyncio
import json
import random
import time
import uuid
from pathlib import Path
from statistics import mean, pstdev

import pytrio as trio
from tqdm import tqdm

from pytrio_shim.shim import Shim, serve
from rondo import box, config, eval, harness, trajectory

ROOT = Path(__file__).resolve().parents[2]


def new_run_dir() -> Path:
    """runs/<时间>/：一次运行的全部产物。两个 rollout 同一秒启动（评测各占一个端口同时跑）会算出同一个名字：
    名字被占了就往后挪一秒。"""
    stamp = time.time()
    while True:
        run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp))
        try:
            run_dir.mkdir(parents=True)
            return run_dir
        except FileExistsError:
            stamp += 1


def turn(r: dict) -> dict:
    """轨迹文件里的一行：去掉 token 和 logprobs，只留人读的字段。"""
    return {
        "turn": r["turn"],
        "decision_turn_id": r.get("decision_turn_id"),
        "is_compaction": r.get("is_compaction", False),
        "compaction_index": r.get("compaction_index", 0),
        "context_segment_id": r.get("context_segment_id", 0),
        "prompt_tokens": r.get("prompt_length", len(r["prompt_tokens"])),
        "response_tokens": len(r["response_tokens"]),
        "seconds": r["seconds"],
        "stop_reason": r["stop_reason"],
        "reasoning_tokens": r.get("reasoning_tokens"),
        "forced_close": r.get("forced_close", False),
        "text": r["text"],
        "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in r["tool_calls"]],
    }


async def session(item: dict, cfg, shim: Shim, out_dir: Path, semaphore) -> dict:
    """一个 session：开容器 → 跑 harness → 评分 → 关容器。超时的 session 不评分，reward 记 0；其余的都按它留下的改动评分。"""
    sid, task = item["sid"], item["task"]
    async with semaphore:
        shim.open(sid)
        start = time.time()
        starting = asyncio.create_task(asyncio.to_thread(box.start, sid, task["image"]))
        try:
            await asyncio.shield(starting)
            code, out, err, timed_out = await asyncio.to_thread(
                box.run, sid, harness.script(
                    item["harness"], sid, task, cfg.mcp,
                    context_window=cfg.context_window, compact_token_limit=cfg.compact_token_limit,
                ), cfg.timeout
            )
            if out:
                (out_dir / f"{sid}.harness.jsonl").write_text(out)
            if err:
                (out_dir / f"{sid}.harness.err").write_text(err)
            if timed_out:
                failed = "timeout"
            elif shim.sessions[sid].compaction_limited:
                failed = "compaction limit"
            elif shim.sessions[sid].limited:  # 被 max_turns 拦下的。Codex、Claude Code 以退出码 1 结束，pi 以 0 结束：按原因记，不看退出码
                failed = "turn limit"
            elif code:
                failed = f"harness exited with code {code}"
            else:
                failed = None
            eval_start = time.time()
            # 超时的不评：harness 还在容器里跑，文件还在变。
            # 撞上请求数或 compaction 上限（shim 回 400，harness 退出）或者中途崩了的照常评：改动都还在容器里，
            # 评的是改动对不对，不是 harness 有没有体面地收尾
            reward = 0.0 if timed_out else await asyncio.to_thread(eval.score, sid, task, cfg.eval_timeout, out_dir)
        finally:
            await asyncio.gather(starting, return_exceptions=True)  # Ctrl+C 时 docker run 可能还没结束：等它结束再关容器
            box.remove(sid)  # 同步调用：Ctrl+C 取消到这里时也一定把容器删掉
            box.remove(f"{sid}-eval")  # 评分做到一半被打断时，评分容器也要关：不然要等它跑完，进程才退得出
            state = shim.sessions[sid]
            requests = shim.close(sid)

        result = {
            "sid": sid,
            "task": task["id"],
            "harness": item["harness"],
            "reward": reward,
            "failed": failed,
            "seconds": round(eval_start - start, 1),
            "eval_seconds": round(time.time() - eval_start, 1),
            "decision_turns": state.decision_turns,
            "compactions": state.compactions,
            "context_segments": len({r.get("context_segment_id", 0) for r in requests}),
            "blocked_compactions": state.blocked_compactions,
            "requests": requests,
        }
        (out_dir / f"{sid}.trace.jsonl").write_text(
            "".join(json.dumps(turn(r), ensure_ascii=False) + "\n" for r in requests)
        )
        summary = {key: value for key, value in result.items() if key != "requests"} | {"turns": len(requests)}
        (out_dir / f"{sid}.result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        if requests and "body" in requests[-1]:  # 最后一次请求带着整段对话：留作单测的请求样例
            (out_dir / f"{sid}.request.json").write_text(
                json.dumps(requests[-1]["body"], ensure_ascii=False, indent=2)
            )
        return result


async def run(cfg, shim: Shim, step: int, out_dir: Path, position: int = 0, picked: list[dict] | None = None) -> list[dict]:
    """一步的 rollout：tasks_per_step 道题，每道题 sessions_per_task 个 session。返回每个 session 一条的结果。
    picked 给定就用给定的题（训练按打乱顺序每步切一块）；不给就随机抽（standalone rollout / 评测）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:6]  # 容器名在全机器上不能重复：每次 rollout 一个标记
    if picked is None:
        picked = random.sample(cfg.tasks, cfg.tasks_per_step)
    plan = [  # 容器名都带 rondo- 前缀：进程被 kill -9 之后，残留的容器可以按这个名字找出来清掉
        {"sid": f"rondo-{tag}-{step:04d}-{ti:02d}-{k:02d}", "task": task, "harness": cfg.harness}
        for ti, task in enumerate(picked)
        for k in range(cfg.sessions_per_task)
    ]
    box.pull([task["image"] for task in picked])  # 本地有的镜像不拉，这一步平时不联网
    semaphore = asyncio.Semaphore(cfg.concurrency)
    finished: list[dict] = []
    bar = tqdm(total=len(plan), position=position, leave=False, dynamic_ncols=True, desc=f"rollout step {step}")

    async def tracked(item: dict) -> dict:
        finished.append(await session(item, cfg, shim, out_dir, semaphore))
        bar.update(1)
        bar.set_postfix(
            failed=sum(r["failed"] is not None for r in finished),
            reward=round(mean(r["reward"] for r in finished), 3),
        )
        return finished[-1]

    results = await asyncio.gather(*(tracked(item) for item in plan), return_exceptions=True)
    bar.close()
    for result in results:
        if isinstance(result, BaseException):
            raise result  # 等其余 session 都收了尾再抛：不留容器
    return results


def stats(sessions: list[dict]) -> dict:
    """一步 rollout 的统计：进度条、终端和 SwanLab 都用这一份。"""
    rewards = [s["reward"] for s in sessions]
    groups: dict[str, list[float]] = {}
    for s in sessions:
        groups.setdefault(s["task"], []).append(s["reward"])
    return {
        "rollout/sessions": len(sessions),
        "rollout/failed": sum(s["failed"] is not None for s in sessions),
        "rollout/reward_mean": mean(rewards),
        "rollout/reward_std": pstdev(rewards),
        "rollout/zero_variance_groups": mean(len(set(g)) == 1 for g in groups.values()),
        "rollout/decision_turns_mean": mean(s.get("decision_turns", len(s["requests"])) for s in sessions),
        "rollout/compactions": sum(s.get("compactions", 0) for s in sessions),
        "rollout/context_segments": sum(s.get("context_segments", len(trajectory.chains(s["requests"]))) for s in sessions),
        "rollout/blocked_compactions": sum(s.get("blocked_compactions", 0) for s in sessions),
        "rollout/eval_seconds": mean(s["eval_seconds"] for s in sessions),
    }


def main() -> None:
    """只 rollout、不训练：在基座模型（或某一步存档的权重）上跑一轮，把轨迹和统计留在 runs/ 里。"""
    parser = argparse.ArgumentParser(description="只 rollout、不训练")
    parser.add_argument("config", help="例子的 config.yaml")
    parser.add_argument("--harness", choices=list(harness.RECIPES), help="覆盖配置里的 harness")
    parser.add_argument("--sessions", type=int, help="每个任务几个 session，覆盖配置")
    parser.add_argument("--checkpoint", help="某一步存档的 weights URI（runs/<时间>/checkpoints.jsonl 里）")
    parser.add_argument("--model", help="只覆盖本次独立 rollout 的基座；训练基座用 config.yaml 的 model")
    parser.add_argument("--port", type=int, default=9000, help="shim 监听的端口。两个评测同时跑：各占一个端口")
    args = parser.parse_args()
    cfg = config.load(args.config)
    cfg.harness = args.harness or cfg.harness
    cfg.sessions_per_task = args.sessions or cfg.sessions_per_task
    harness.SHIM = f"http://host.docker.internal:{args.port}"  # 配方把它写进给 harness 的环境变量、配置文件

    trio.configure(sampling_request_max_in_flight=cfg.concurrency)  # 同 rondo.train：在途请求的默认上限是 16
    model = args.model or cfg.model
    sampler = trio.ServiceClient().create_sampling_client(model, model_path=args.checkpoint)
    assert sampler.model_id == model, f"model mismatch: config={model}, sampler={sampler.model_id}"
    print(f"PyTRIO base model: {sampler.model_id}", flush=True)
    shim = Shim(
        sampler,
        sampler.get_tokenizer(),
        model=sampler.model_id,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_turns=cfg.max_turns,
        max_compactions=cfg.max_compactions,
        thinking=cfg.thinking,
        reasoning_budget=cfg.reasoning_budget,
        keep_requests=True,  # 只 rollout 的时候把请求体也记下来
    )
    serve(shim, port=args.port)
    run_dir = new_run_dir()
    sessions = asyncio.run(run(cfg, shim, 0, run_dir / "step-0000"))
    summary = stats(sessions) | trajectory.build(sessions, len(shim.tokenizer))[1]
    (run_dir / "stats.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{run_dir}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
