"""训练主循环：同步权重 → rollout → reward 变成 advantage → PyTRIO 更新 → 存档 → SwanLab，然后回到第一步。

    python -m rondo.train examples/smoke/config.yaml

每一步（全走 PyTRIO 的异步 API）：
  1. save_weights_and_get_sampling_client_async()：把当前权重交给 shim，rollout 用它采样
  2. rollout.run：开容器、跑 harness、评分
  3. trajectory.build_segments：reward → 组内 advantage → 带轨迹归属的 Datum
  4. 按 optimization_batch_size 分 batch，依次 forward_backward_async → optim_step_async
  5. 按 save_every 存档（最后一步一定存），把这步的 metrics 用 swanlab.log 记一行

本地不做任何梯度计算：前向、反向、优化器更新都在 PyTRIO 远端，这里只准备数据、控制循环。
"""

import argparse
import asyncio
import json
import random
import signal
import sys
import time
from pathlib import Path

import pytrio as trio
import swanlab
from tqdm import tqdm

from pytrio_shim.shim import Shim, serve
from rondo import config, curriculum, rollout, trajectory
from rondo.rollout import new_run_dir


async def save(trainer, run_dir: Path, step: int, run) -> None:
    """第 step 步更新完之后存档。state 带着优化器状态，用来续训；weights 用来采样。记一行到 checkpoints.jsonl。"""
    name = f"rondo-step-{step:06d}"
    weights, state = await asyncio.gather(  # 两次保存互不依赖：都提交之后再一起等
        await trainer.save_weights_for_sampler_async(f"{name}-sampler"),
        await trainer.save_state_async(f"{name}-state"),
    )
    record = {"step": step, "weights": weights.path, "state": state.path, "swanlab_id": run.id}
    with (run_dir / "checkpoints.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


def report(bar, line: str) -> None:
    """每个 step 结束打一行摘要（完整的指标都在 SwanLab）。终端里打在进度条上方；
    输出被重定向到文件时另起一行：tqdm 的进度条不以换行结束，不另起一行摘要就跟它粘在一起。"""
    if sys.stdout.isatty():
        bar.write(line)
    else:
        print(f"\n{line}", flush=True)


def batch_usage(segments: list[trajectory.TrajectorySegment]) -> dict:
    """实际送入 PyTRIO 的本地数据量；输入 token 包含图片展开后的长度。"""
    data = [segment.datum for segment in segments]
    return {
        "trajectories": len({segment.trajectory_id for segment in segments}),
        "segments": len(segments),
        "model_input_tokens": int(sum(len(datum.model_input) for datum in data)),
        "advantage_tokens": int(sum(
            value != 0
            for datum in data
            for value in datum.loss_fn_inputs["advantages"].data
        )),
    }


def batch_record(index: int, segments: list[trajectory.TrajectorySegment], out, opt, seconds: dict) -> dict:
    return {
        "batch": index,
        "trajectory_ids": list(dict.fromkeys(segment.trajectory_id for segment in segments)),
        "segments": [
            {
                "trajectory_id": segment.trajectory_id,
                "context_segment_id": segment.context_segment_id,
                "chain_index": segment.chain_index,
            }
            for segment in segments
        ],
        "local": batch_usage(segments),
        "forward_backward_metrics": out.metrics,
        "optim_metrics": opt.metrics,
        "seconds": seconds,
    }


async def loop(cfg, trainer, shim: Shim, run, run_dir: Path, first_step: int) -> None:
    """从 first_step 训到 cfg.steps；普通任务按 epoch 洗牌，Neso 由课程树逐 step 采样。"""
    bar = tqdm(total=cfg.steps, initial=first_step, position=0, dynamic_ncols=True, desc="train")
    base = list(cfg.tasks)
    per_epoch = max(1, len(base) // cfg.tasks_per_step)
    order, ordered_epoch = [], -1
    course = None
    if cfg.curriculum:
        inherited = (
            run_dir / f"step-{first_step - 1:04d}" / "curriculum.json" if first_step
            else cfg.curriculum_from
        )
        course = (
            curriculum.Curriculum.load(base, cfg.curriculum, inherited) if inherited
            else curriculum.Curriculum(base, cfg.curriculum)
        )
        course.save(run_dir / "curriculum.json")
    for step in range(first_step, cfg.steps):
        if course:
            picked = course.pick(cfg.tasks_per_step, step)
        else:
            epoch, idx = divmod(step, per_epoch)
            if epoch != ordered_epoch:
                order = list(base)
                random.Random(epoch).shuffle(order)
                ordered_epoch = epoch
            picked = order[idx * cfg.tasks_per_step:(idx + 1) * cfg.tasks_per_step]
        clock = time.time()
        shim.sampler = await trainer.save_weights_and_get_sampling_client_async()
        assert shim.sampler.model_id == trainer.model_id, (
            f"model mismatch: trainer={trainer.model_id}, sampler={shim.sampler.model_id}"
        )
        synced = time.time()
        sessions = await rollout.run(cfg, shim, step, run_dir / f"step-{step:04d}", position=1, picked=picked)
        rolled = time.time()
        segments, metrics = trajectory.build_segments(
            sessions, len(shim.tokenizer), turn_advantage_weight=cfg.turn_advantage_weight,
            advantage_std_floor=cfg.advantage_std_floor, progress_weight=cfg.progress_weight,
        )
        batches = trajectory.optimization_segment_batches(segments, cfg.optimization_batch_size)
        data = [segment.datum for batch in batches for segment in batch]
        if cfg.neso and not any(session["requests"] for session in sessions):
            raise RuntimeError("Neso rollout produced no model requests")
        remote = {}
        train_rows, opt_rows, records = [], [], []
        for index, batch_segments in enumerate(batches):
            batch = [segment.datum for segment in batch_segments]
            forward_started = time.time()
            out = await (await trainer.forward_backward_async(
                batch, loss_fn=cfg.loss_fn, loss_fn_config=cfg.loss_fn_config
            ))
            optim_started = time.time()
            opt = await (await trainer.optim_step_async(trio.AdamParams(
                learning_rate=cfg.lr, beta1=cfg.adam_beta1, beta2=cfg.adam_beta2,
                weight_decay=cfg.adam_weight_decay,
            )))
            optim_finished = time.time()
            train_rows.append(out.metrics)
            opt_rows.append(opt.metrics)
            seconds = {
                "forward_backward": optim_started - forward_started,
                "optim_step": optim_finished - optim_started,
            }
            records.append(batch_record(index, batch_segments, out, opt, seconds))
            remote |= {f"batch/{index}/train/{key}": value for key, value in out.metrics.items()}
            remote |= {f"batch/{index}/opt/{key}": value for key, value in opt.metrics.items()}
            remote |= {f"batch/{index}/{key}": value for key, value in batch_usage(batch_segments).items()}
            remote |= {f"batch/{index}/seconds_{key}": value for key, value in seconds.items()}
        for rows, prefix in ((train_rows, "train"), (opt_rows, "opt")):
            remote |= {
                f"{prefix}/{key}": sum(row[key] for row in rows) / len(rows)
                for key in rows[0]
            } if rows else {}
        if train_rows:
            remote |= {
                f"train_total/{key}": sum(row[key] for row in train_rows)
                for key in ("loss_sum", "token_count") if key in train_rows[0]
            }
        ledger = {
            "step": step,
            "loss_fn": cfg.loss_fn,
            "loss_fn_config": cfg.loss_fn_config,
            "batches": records,
        }
        (run_dir / f"step-{step:04d}" / "update.json").write_text(
            json.dumps(ledger, ensure_ascii=False, indent=2) + "\n"
        )
        updated = time.time()
        local_usage = batch_usage(segments)
        if course:
            newly_qualified = course.record(sessions)
            course.save(run_dir / f"step-{step:04d}" / "curriculum.json")
        if step == cfg.steps - 1 or cfg.save_every and (step + 1) % cfg.save_every == 0:
            await save(trainer, run_dir, step, run)
            if course:
                course.save(run_dir / "curriculum.json")
        metrics = (
            rollout.stats(sessions)
            | rollout.session_metrics(sessions)
            | metrics
            | remote
            | {"train/samples": len(data), "train/optimizer_steps": len(batches)}
            | {f"train/{key}": value for key, value in local_usage.items()}
            | {"train/skipped_trajectories": len(sessions) - local_usage["trajectories"]}
            | (course.metrics() | {"curriculum/newly_qualified": newly_qualified} if course else {})
            | {
                "time/sync": synced - clock,
                "time/rollout": rolled - synced,
                "time/update": updated - rolled,
                "time/save": time.time() - updated,
                "time/step": time.time() - clock,
            }
        )
        swanlab.log(metrics, step=cfg.step_offset + step)
        bar.update()
        loss = metrics.get("train/loss_mean")
        bar.set_postfix(loss=f"{loss:.3g}" if loss is not None else "n/a", reward=round(metrics["rollout/reward_mean"], 3))
        report(
            bar,
            f"step {step}: reward {metrics['rollout/reward_mean']:.3g}, "
            f"failed {metrics['rollout/failed']}/{metrics['rollout/sessions']}, samples {len(data)}, "
            f"breaks {metrics['trajectory/breaks']}, outside vocab {metrics['trajectory/outside_vocab']}, "
            f"{'no update' if loss is None else f'loss {loss:.3g}'}, {metrics['time/step']:.0f}s",
        )
    bar.close()


async def main(cfg) -> None:
    """新训：从基座或 init_from checkpoint 建 trainer，开新的 SwanLab 实验。续训：恢复最近存档，接着上次的实验往下记。"""
    # Ctrl+C → 取消 main 任务，session 的 finally 靠这个收容器，cli() 把它变成退出码 130。
    # 不靠 asyncio 和 SwanLab 默认那一套（抛 KeyboardInterrupt）：进程要是带着"忽略 SIGINT"启动
    # （脚本里用 & 放到后台就是这样），它们一个不装 handler，一个收尾后把 SIGINT 还原成忽略，Ctrl+C 就没用了。
    # 装在 swanlab.init 之前：SwanLab 会记住它，收到 Ctrl+C 时先把实验标成 aborted，再轮到它
    task = asyncio.current_task()

    def interrupt(signum, frame) -> None:
        if not task.cancelling():
            task.cancel()  # 再按一次也不理：容器还没收干净，再取消一次就把收尾那几行跳过去了

    signal.signal(signal.SIGINT, interrupt)
    trio.configure(sampling_request_max_in_flight=cfg.concurrency)  # SDK 默认 16 个请求在途；一个 session 同时只有一个请求，给到 concurrency
    service = trio.ServiceClient()
    task_metadata = {"display_name": cfg.display_name, "description": cfg.description}
    if cfg.resume:
        run_dir = Path(cfg.resume)  # 产物继续写进上次的 runs/<时间>/
        last = json.loads((run_dir / "checkpoints.jsonl").read_text().splitlines()[-1])
        run = swanlab.init(config=cfg.path, resume="must", id=last["swanlab_id"], **cfg.swanlab)
        trainer = await service.create_training_client_from_state_with_optimizer_async(last["state"], **task_metadata)
        first_step = last["step"] + 1
    else:
        run_dir = new_run_dir()
        run = swanlab.init(config=cfg.path, **cfg.swanlab)
        if cfg.init_from:
            trainer = await service.create_training_client_from_state_async(cfg.init_from, **task_metadata)
        else:
            trainer = await service.create_lora_training_client_async(cfg.model, rank=cfg.lora_rank, **task_metadata)
        first_step = 0
    assert trainer.model_id == cfg.model, f"model mismatch: config={cfg.model}, trainer={trainer.model_id}"
    print(f"run dir: {run_dir}\nPyTRIO base model: {trainer.model_id}", flush=True)
    shim = Shim(
        None,  # sampler：每一步同步权重之后才有
        trainer.get_tokenizer(),
        model=cfg.model,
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
    )
    serve(shim)
    await loop(cfg, trainer, shim, run, run_dir, first_step)
    swanlab.finish()


def cli() -> None:
    parser = argparse.ArgumentParser(description="训练：每个 step 一次 rollout + 一到多次优化更新")
    parser.add_argument("config", help="例子的 config.yaml")
    try:
        asyncio.run(main(config.load(parser.parse_args().config)))
    except asyncio.CancelledError:
        sys.exit(130)  # Ctrl+C 的退出码（128 + SIGINT）。接着训：把 resume 填成这次的 runs/<时间>


if __name__ == "__main__":
    cli()
