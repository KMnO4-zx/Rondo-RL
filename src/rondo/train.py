"""训练主循环：同步权重 → rollout → reward 变成 advantage → PyTRIO 更新 → 存档 → SwanLab，然后回到第一步。

    python -m rondo.train examples/smoke/config.yaml

每一步（全走 PyTRIO 的异步 API）：
  1. save_weights_and_get_sampling_client_async()：把当前权重交给 shim，rollout 用它采样
  2. rollout.run：开容器、跑 harness、评分
  3. trajectory.build_segments：reward → 组内 advantage → 带轨迹归属的 Datum
  4. forward_backward_async → optim_step_async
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
from rondo import config, rollout, trajectory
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


async def loop(cfg, trainer, shim: Shim, run, run_dir: Path, first_step: int) -> None:
    """从 first_step 训到 cfg.steps。外层进度条按 step 走，rollout 的进度条在它下面一层。
    任务按 epoch 走：每个 epoch 把全部题洗牌一次，每步顺序切 tasks_per_step 道，一轮里每题恰好训一次、不重不漏。"""
    bar = tqdm(total=cfg.steps, initial=first_step, position=0, dynamic_ncols=True, desc="train")
    base = list(cfg.tasks)
    per_epoch = max(1, len(base) // cfg.tasks_per_step)
    order, ordered_epoch = [], -1
    for step in range(first_step, cfg.steps):
        epoch, idx = divmod(step, per_epoch)
        if epoch != ordered_epoch:
            order = list(base)
            random.Random(epoch).shuffle(order)  # 种子=epoch 号：同一轮顺序固定，续训能复现同一顺序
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
        segments, metrics = trajectory.build_segments(sessions, len(shim.tokenizer))
        data = [segment.datum for segment in segments]
        remote = {}
        if data:  # 各组的 reward 都相同时 advantage 全为 0，没有可训练的样本：这一步不更新
            out = await (await trainer.forward_backward_async(
                data, loss_fn=cfg.loss_fn, loss_fn_config=cfg.loss_fn_config
            ))
            opt = await (await trainer.optim_step_async(trio.AdamParams(learning_rate=cfg.lr)))
            remote = {f"train/{k}": v for k, v in out.metrics.items()}
            remote |= {f"opt/{k}": v for k, v in opt.metrics.items()}
        updated = time.time()
        if step == cfg.steps - 1 or cfg.save_every and (step + 1) % cfg.save_every == 0:  # 最后一步一定存：训练结果不能丢
            await save(trainer, run_dir, step, run)
        metrics = (
            rollout.stats(sessions)
            | metrics
            | remote
            | {"train/samples": len(data)}
            | {
                "time/sync": synced - clock,
                "time/rollout": rolled - synced,
                "time/update": updated - rolled,
                "time/save": time.time() - updated,
                "time/step": time.time() - clock,
            }
        )
        swanlab.log(metrics, step=step)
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
    if cfg.resume:
        run_dir = Path(cfg.resume)  # 产物继续写进上次的 runs/<时间>/
        last = json.loads((run_dir / "checkpoints.jsonl").read_text().splitlines()[-1])
        run = swanlab.init(config=cfg.path, resume="must", id=last["swanlab_id"], **cfg.swanlab)
        trainer = await service.create_training_client_from_state_with_optimizer_async(last["state"])
        first_step = last["step"] + 1
    else:
        run_dir = new_run_dir()
        run = swanlab.init(config=cfg.path, **cfg.swanlab)
        if cfg.init_from:
            trainer = await service.create_training_client_from_state_async(cfg.init_from)
        else:
            trainer = await service.create_lora_training_client_async(cfg.model, rank=cfg.lora_rank)
        first_step = 0
    assert trainer.model_id == cfg.model, f"model mismatch: config={cfg.model}, trainer={trainer.model_id}"
    print(f"run dir: {run_dir}\nPyTRIO base model: {trainer.model_id}", flush=True)
    shim = Shim(
        None,  # sampler：每一步同步权重之后才有
        trainer.get_tokenizer(),
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_turns=cfg.max_turns,
        max_compactions=cfg.max_compactions,
        thinking=cfg.thinking,
        reasoning_budget=cfg.reasoning_budget,
    )
    serve(shim)
    await loop(cfg, trainer, shim, run, run_dir, first_step)
    swanlab.finish()


def cli() -> None:
    parser = argparse.ArgumentParser(description="训练：每个 step 一次 rollout + 一次更新")
    parser.add_argument("config", help="例子的 config.yaml")
    try:
        asyncio.run(main(config.load(parser.parse_args().config)))
    except asyncio.CancelledError:
        sys.exit(130)  # Ctrl+C 的退出码（128 + SIGINT）。接着训：把 resume 填成这次的 runs/<时间>


if __name__ == "__main__":
    cli()
