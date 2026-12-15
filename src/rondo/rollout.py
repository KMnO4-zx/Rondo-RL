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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

import pytrio as trio
from tqdm import tqdm

from pytrio_shim.shim import Shim, serve
from rondo import box, config, eval, harness, neso, robot, trajectory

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
        "sample_calls": r.get("sample_calls", []),
        "reasoning_tokens": r.get("reasoning_tokens"),
        "forced_close": r.get("forced_close", False),
        "text": r["text"],
        "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in r["tool_calls"]],
    }


async def session(item: dict, cfg, shim: Shim, out_dir: Path, semaphore) -> dict:
    """一个 session：开容器 → 跑 harness → 评分 → 关容器；Neso 另取逐 turn privileged progress。"""
    sid, task = item["sid"], item["task"]
    async with semaphore:
        state = shim.open(sid)
        robot_session = robot.RobotSession(sid, task, cfg, state) if "robot" in task else None
        if robot_session:
            state.before_request = robot_session.before_request
        start = time.time()
        starting = asyncio.create_task(asyncio.to_thread(
            box.start, sid, task["image"], robot.mounts() if robot_session else ()
        ))
        try:
            await asyncio.shield(starting)
            mcp = await robot_session.start() if robot_session else cfg.mcp
            code, out, err, timed_out = await asyncio.to_thread(
                box.run, sid, harness.script(
                    item["harness"], sid, task, mcp,
                    context_window=cfg.context_window, compact_token_limit=cfg.compact_token_limit,
                    reasoning_effort=cfg.reasoning_effort,
                ), cfg.timeout
            )
            if out:
                (out_dir / f"{sid}.harness.jsonl").write_text(out)
            if err:
                (out_dir / f"{sid}.harness.err").write_text(err)
            if timed_out:
                failed = "timeout"
            elif state.stagnated:
                failed = "progress stagnation"
            elif state.compaction_limited:
                failed = "compaction limit"
            elif state.limited:
                failed = "turn limit"
            elif code:
                failed = f"harness exited with code {code}"
            else:
                failed = None
            eval_start = time.time()
            robot_result = {}
            if robot_session:
                robot_result = await robot_session.finalize()
                success = robot_result["task_success"] and not timed_out
                progress = robot_result["peak_progress"] if cfg.trajectory_progress == "peak" else robot_result["progress_history"][-1]
                reward = neso.trajectory_reward(success, state.decision_turns, progress, cfg)
                robot_result["task_success"] = success
                (out_dir / f"{sid}.outcome.json").write_text(json.dumps(robot_result, ensure_ascii=False, indent=2))
            else:
                reward = 0.0 if timed_out else await asyncio.to_thread(eval.score, sid, task, cfg.eval_timeout, out_dir)
        finally:
            await asyncio.gather(starting, return_exceptions=True)
            box.remove(sid)
            box.remove(f"{sid}-eval")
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
        } | {
            key: robot_result[key] for key in ("progress_history", "peak_progress", "task_success", "stagnated")
            if robot_result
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
    # 每个运行中的 harness 占一个阻塞线程，机器人控制调用还需要独立线程。
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=max(32, 2 * cfg.concurrency))
    )
    robot_tasks = ["robot" in task for task in cfg.tasks]
    assert all(robot_tasks) == any(robot_tasks), "robot and filesystem tasks cannot share one rollout config"
    if any(robot_tasks):
        assert cfg.harness == "codex" and cfg.neso and cfg.neso.get("simulator_python")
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


def sampling_usage(requests: list[dict]) -> dict:
    """一次轨迹的真实采样调用量；旧轨迹没有 sample_calls 时按每次请求一次调用估算。"""
    calls = [
        call for request in requests
        for call in request.get("sample_calls", [{
            "input_tokens": request.get("prompt_length", len(request["prompt_tokens"])),
            "output_tokens": len(request["response_tokens"]),
            "seconds": request.get("seconds", 0.0),
        }])
    ]
    return {
        "sampling_calls": len(calls),
        "sampling_input_tokens": sum(call["input_tokens"] for call in calls),
        "sampling_output_tokens": sum(call["output_tokens"] for call in calls),
        "sampling_seconds": sum(call.get("seconds", 0.0) for call in calls),
    }


def success(session: dict) -> float:
    return float(session.get("task_success", session["reward"] == 1.0))


def session_metrics(sessions: list[dict]) -> dict:
    """逐 session 的 SwanLab 指标；sid 内含 step，跨 step 不覆盖。"""
    metrics = {}
    for session in sessions:
        prefix = f"session/{session['sid']}"
        usage = sampling_usage(session["requests"])
        metrics |= {
            f"{prefix}/reward": session["reward"],
            f"{prefix}/success": success(session),
            f"{prefix}/failed": float(session["failed"] is not None),
            f"{prefix}/decision_turns": session.get("decision_turns", len(session["requests"])),
            **{f"{prefix}/{key}": value for key, value in usage.items()},
        }
        if "progress_history" in session:
            metrics |= {
                f"{prefix}/final_progress": session["progress_history"][-1],
                f"{prefix}/peak_progress": session["peak_progress"],
                f"{prefix}/stagnated": float(session["stagnated"]),
            }
    return metrics


def stats(sessions: list[dict]) -> dict:
    """一步 rollout 的统计：进度条、终端和 SwanLab 都用这一份。"""
    rewards = [s["reward"] for s in sessions]
    usages = [sampling_usage(session["requests"]) for session in sessions]
    groups: dict[str, list[float]] = {}
    for s in sessions:
        groups.setdefault(s["task"], []).append(s["reward"])
    return {
        "rollout/sessions": len(sessions),
        "rollout/failed": sum(s["failed"] is not None for s in sessions),
        "rollout/reward_mean": mean(rewards),
        "rollout/reward_std": pstdev(rewards),
        "rollout/success_rate": mean(success(session) for session in sessions),
        "rollout/sampling_calls": sum(usage["sampling_calls"] for usage in usages),
        "rollout/sampling_input_tokens": sum(usage["sampling_input_tokens"] for usage in usages),
        "rollout/sampling_output_tokens": sum(usage["sampling_output_tokens"] for usage in usages),
        "rollout/sampling_seconds": sum(usage["sampling_seconds"] for usage in usages),
        "rollout/zero_variance_groups": mean(len(set(g)) == 1 for g in groups.values()),
        "rollout/decision_turns_mean": mean(s.get("decision_turns", len(s["requests"])) for s in sessions),
        "rollout/compactions": sum(s.get("compactions", 0) for s in sessions),
        "rollout/context_segments": sum(s.get("context_segments", len(trajectory.chains(s["requests"]))) for s in sessions),
        "rollout/blocked_compactions": sum(s.get("blocked_compactions", 0) for s in sessions),
        "rollout/eval_seconds": mean(s["eval_seconds"] for s in sessions),
    } | ({
        "rollout/final_progress": mean(s["progress_history"][-1] for s in sessions),
        "rollout/peak_progress": mean(s["peak_progress"] for s in sessions),
        "rollout/stagnated": sum(s["stagnated"] for s in sessions),
    } if "progress_history" in sessions[0] else {})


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
        context_window=cfg.context_window,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        stop_token_ids=cfg.stop_token_ids,
        reasoning_effort=cfg.reasoning_effort,
        max_turns=cfg.max_turns,
        max_compactions=cfg.max_compactions,
        thinking=cfg.thinking,
        reasoning_budget=cfg.reasoning_budget,
        keep_requests=True,  # 只 rollout 的时候把请求体也记下来
    )
    serve(shim, port=args.port)
    run_dir = new_run_dir()
    sessions = asyncio.run(run(cfg, shim, 0, run_dir / "step-0000"))
    summary = stats(sessions) | session_metrics(sessions) | trajectory.build(
        sessions, len(shim.tokenizer), turn_advantage_weight=cfg.turn_advantage_weight,
        advantage_std_floor=cfg.advantage_std_floor, progress_weight=cfg.progress_weight,
    )[1]
    (run_dir / "stats.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{run_dir}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
