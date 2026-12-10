"""train.py（离线）：PyTRIO 的训练端是假的（samples.FakeTrainer），SwanLab 用 disabled 模式（真的 SDK，不联网）。
先带着假的 docker 和 harness 把整条循环走两步，再测"新训""续训""Ctrl+C"各自是怎么接线的。"""

import asyncio
import json
import signal

import pytrio as trio
import pytest
import swanlab

from pytrio_shim.shim import Shim, serve
from rondo import config, harness, rollout, train
from samples import MODEL, FakeService, FakeTrainer, session
from test_rollout import MODES, port, script, smoke_config


@pytest.fixture(autouse=True)
def restore_sigint():
    """train.main 会换掉进程的 SIGINT handler；测完还原，不然 pytest 自己的 Ctrl+C 就没了。"""
    original = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, original)


def record_swanlab(monkeypatch) -> tuple[list[dict], list[tuple[dict, int]]]:
    """记下 swanlab.init 收到的参数和 swanlab.log 的每一行；SwanLab 本身照常运行。"""
    inits, logged = [], []
    real_init, real_log = swanlab.init, swanlab.log

    def init(**kwargs):
        inits.append(kwargs)
        return real_init(**kwargs)

    def log(data, step=None):
        logged.append((dict(data), step))
        real_log(data, step=step)

    monkeypatch.setattr(swanlab, "init", init)
    monkeypatch.setattr(swanlab, "log", log)
    return inits, logged


def offline(cfg, steps: int):
    """测试用的配置：SwanLab 不联网。"""
    cfg.steps, cfg.swanlab = steps, {"mode": "disabled", "project": "rondo-test"}
    return cfg


def live_shim(tokenizer, monkeypatch) -> tuple[Shim, object]:
    """把 shim 真的起起来，再把配方里的地址指到它：假的 harness 是另一个进程，只能走网络找 shim。"""
    shim = Shim(None, tokenizer, model=MODEL)
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    return shim, server


async def test_each_step_syncs_the_weights_rolls_out_updates_saves_and_logs(tokenizer, tmp_path, monkeypatch, fake_docker, capsys):
    monkeypatch.setenv("FAKE_AGENT_MODES", json.dumps(MODES))
    cfg = offline(smoke_config("claude_code"), 2)
    shim, server = live_shim(tokenizer, monkeypatch)
    trainer = FakeTrainer(tokenizer, [script, script])
    _, logged = record_swanlab(monkeypatch)
    try:
        run = swanlab.init(config=cfg.path, **cfg.swanlab)
        await train.loop(cfg, trainer, shim, run, tmp_path / "run", 0)
        swanlab.finish()
    finally:
        server.should_exit = True

    # 每一步都是这个次序：同步权重 → 前向反向 → 优化器走一步 → 存两种档
    assert [c[0] for c in trainer.calls] == ["sync", "forward_backward", "optim_step", "save_weights", "save_state"] * 2
    updates = [c[1:] for c in trainer.calls if c[0] == "forward_backward"]
    assert [loss_fn for _, loss_fn, _ in updates] == ["importance_sampling"] * 2
    assert [loss_fn_config for _, _, loss_fn_config in updates] == [None] * 2
    assert [len(data) for data, _, _ in updates] == [4, 4]  # 四条链：每个 session 一条
    assert [c[1] for c in trainer.calls if c[0] == "optim_step"] == [cfg.lr, cfg.lr]
    assert [c[1] for c in trainer.calls if c[0] == "save_weights"] == [f"rondo-step-{step:06d}-sampler" for step in (0, 1)]
    assert [c[1] for c in trainer.calls if c[0] == "save_state"] == [f"rondo-step-{step:06d}-state" for step in (0, 1)]

    # shim 每一步都换上新同步的 sampler，两步的请求分别落在各自的 sampler 上（solve 2 + idle 2 + crash 2 + hang 1 = 7 次）
    assert shim.sampler is trainer.samplers[-1] and [len(s.calls) for s in trainer.samplers] == [7, 7]

    checkpoints = [json.loads(line) for line in (tmp_path / "run" / "checkpoints.jsonl").read_text().splitlines()]
    assert checkpoints == [
        {
            "step": step,
            "weights": f"trio://checkpoint/rondo-step-{step:06d}-sampler",
            "state": f"trio://checkpoint/rondo-step-{step:06d}-state",
            "swanlab_id": run.id,
        }
        for step in (0, 1)
    ]
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["checkpoints.jsonl", "step-0000", "step-0001"]
    assert shim.sessions == {} and not any(fake_docker.iterdir())  # 两步跑完，session 和容器都清干净了

    # SwanLab 每步一行：rollout 和 trajectory 的统计、PyTRIO 返回的指标、计时
    assert [step for _, step in logged] == [0, 1]
    first = logged[0][0]
    assert {"rollout/reward_mean", "rollout/failed", "trajectory/breaks", "train/loss_mean", "opt/grad_norm", "time/step"} <= first.keys()
    assert first["rollout/reward_mean"] == 0.5 and first["train/samples"] == 4
    assert first["train/loss_mean"] == 0.5 and first["train/token_count"] == 12 and first["opt/grad_norm"] == 0.25
    assert sum(first[f"time/{part}"] for part in ("sync", "rollout", "update", "save")) <= first["time/step"]

    # 终端上每步一行摘要（这里不是终端，所以各占一行）
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("step ")]
    assert lines == [
        "step 0: reward 0.5, failed 2/4, samples 4, breaks 0, outside vocab 0, loss 0.5, 2s",
        "step 1: reward 0.5, failed 2/4, samples 4, breaks 0, outside vocab 0, loss 0.5, 2s",
    ]


async def test_a_step_where_every_session_gets_the_same_reward_has_nothing_to_train_on(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setenv("FAKE_AGENT_MODES", json.dumps(dict.fromkeys(MODES, "idle")))  # 四个 session 都没做成
    cfg = offline(smoke_config("codex"), 1)
    shim, server = live_shim(tokenizer, monkeypatch)
    trainer = FakeTrainer(tokenizer, [script])
    _, logged = record_swanlab(monkeypatch)
    try:
        await train.loop(cfg, trainer, shim, swanlab.init(config=cfg.path, **cfg.swanlab), tmp_path / "run", 0)
        swanlab.finish()
    finally:
        server.should_exit = True

    assert [c[0] for c in trainer.calls] == ["sync", "save_weights", "save_state"]  # 不更新，档照存
    [(metrics, step)] = logged
    assert step == 0 and metrics["train/samples"] == 0
    assert metrics["rollout/reward_mean"] == 0.0 and metrics["rollout/zero_variance_groups"] == 1.0
    assert not any(key.startswith(("train/loss", "opt/")) for key in metrics)


def stub_rollout(monkeypatch, rewards: list[float]) -> list[int]:
    """把 rollout.run 和 serve 换成不碰 docker、不占端口的替身。返回它记下的跑过的 step。"""
    steps = []

    async def fake_run(cfg, shim, step, out_dir, position=0, picked=None):
        out_dir.mkdir(parents=True)
        steps.append(step)
        return [session(reward, [4, 5]) for reward in rewards]

    monkeypatch.setattr(rollout, "run", fake_run)
    monkeypatch.setattr(train, "serve", lambda shim, port=9000: None)
    return steps


def test_thinking_is_loaded_from_config(tmp_path):
    source = smoke_config("pi").path.read_text()
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = tmp_path / "config.yaml"
    path.write_text(source.replace("thinking: true", "thinking: false", 1))
    assert config.load(path).thinking is False


async def test_multiple_optimization_batches_and_stage_step_offset(tokenizer, tmp_path, monkeypatch):
    cfg = offline(smoke_config("pi"), 1)
    cfg.optimization_batch_size = 2
    cfg.adam_beta2 = 0.98
    cfg.step_offset = 30
    cfg.save_every = 0

    async def four_sessions(cfg, shim, step, out_dir, position=0, picked=None):
        out_dir.mkdir(parents=True)
        rows = []
        for group in range(2):
            for index, reward in enumerate((1.0, 0.0)):
                row = session(reward, [4 + group, 5 + index])
                row["sid"] = f"s{group}-{index}"
                rows.append(row)
        return rows

    monkeypatch.setattr(rollout, "run", four_sessions)
    trainer = FakeTrainer(tokenizer, [script])
    shim = Shim(None, tokenizer, model=MODEL)
    _, logged = record_swanlab(monkeypatch)
    await train.loop(cfg, trainer, shim, swanlab.init(config=cfg.path, **cfg.swanlab), tmp_path / "run", 0)
    swanlab.finish()

    assert [len(call[1]) for call in trainer.calls if call[0] == "forward_backward"] == [2, 2]
    params = [call[2] for call in trainer.calls if call[0] == "optim_step"]
    assert [param.beta2 for param in params] == [0.98, 0.98]
    assert logged[0][1] == 30 and logged[0][0]["train/optimizer_steps"] == 2
    metrics = logged[0][0]
    assert metrics["train/trajectories"] == 4 and metrics["train/segments"] == 4
    assert metrics["train_total/token_count"] == 24
    assert metrics["session/s0-0/success"] == 1.0 and metrics["session/s0-1/success"] == 0.0

    ledger = json.loads((tmp_path / "run" / "step-0000" / "update.json").read_text())
    assert ledger["loss_fn"] == "importance_sampling" and len(ledger["batches"]) == 2
    assert [row["local"]["trajectories"] for row in ledger["batches"]] == [2, 2]
    assert all(row["local"]["model_input_tokens"] > 0 and row["local"]["advantage_tokens"] > 0 for row in ledger["batches"])
    assert all(row["forward_backward_metrics"]["token_count"] == 12 for row in ledger["batches"])
    assert all(row["seconds"]["forward_backward"] >= 0 and row["seconds"]["optim_step"] >= 0 for row in ledger["batches"])


async def test_curriculum_is_saved_per_step_inherited_and_restored_for_resume(tokenizer, tmp_path, monkeypatch):
    rows = [
        *[{"id": f"pick-{index}", "curriculum_node": "pick"} for index in range(5)],
        {"id": "full-0", "curriculum_node": "full", "curriculum_children": ["pick"]},
    ]

    def configured(steps):
        cfg = offline(smoke_config("pi"), steps)
        cfg.tasks = rows
        cfg.tasks_per_step = 1
        cfg.sessions_per_task = 8
        cfg.curriculum = {"unlock_count": 1, "retire_count": 2, "seed": 3}
        cfg.save_every = 1
        return cfg

    async def qualify(cfg, shim, step, out_dir, position=0, picked=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        result = []
        for index in range(8):
            row = session(float(index < 3), [4, 5])
            row["sid"] = f"step-{step}-{index}"
            row["task"] = picked[0]["id"]
            row["task_success"] = index < 3
            result.append(row)
        return result

    monkeypatch.setattr(rollout, "run", qualify)
    run_dir = tmp_path / "run"
    cfg = configured(1)
    await train.loop(cfg, FakeTrainer(tokenizer, [script]), Shim(None, tokenizer, model=MODEL),
                     swanlab.init(config=cfg.path, **cfg.swanlab), run_dir, 0)
    swanlab.finish()
    initial = json.loads((run_dir / "step-0000" / "curriculum.json").read_text())
    assert len(initial["qualified_tasks"]) == 1
    assert (run_dir / "curriculum.json").exists()

    resumed = configured(2)
    await train.loop(resumed, FakeTrainer(tokenizer, [script, script]), Shim(None, tokenizer, model=MODEL),
                     swanlab.init(config=cfg.path, **cfg.swanlab), run_dir, 1)
    swanlab.finish()
    assert (run_dir / "step-0001" / "curriculum.json").exists()

    inherited = configured(1)
    inherited.curriculum_from = str(run_dir)
    new_dir = tmp_path / "next-stage"
    await train.loop(inherited, FakeTrainer(tokenizer, [script]), Shim(None, tokenizer, model=MODEL),
                     swanlab.init(config=cfg.path, **cfg.swanlab), new_dir, 0)
    swanlab.finish()
    transferred = json.loads((new_dir / "curriculum.json").read_text())
    assert set(initial["qualified_tasks"]) <= set(transferred["qualified_tasks"])


def test_lora_and_loss_options_are_loaded_from_config(tmp_path):
    source = smoke_config("pi").path.read_text()
    source = source.replace("lora_rank: 32", "lora_rank: 64", 1)
    source = source.replace("loss_fn: importance_sampling", "loss_fn: ppo", 1)
    source = source.replace(
        "loss_fn_config: null",
        "loss_fn_config:\n  clip_low_threshold: 0.8\n  clip_high_threshold: 1.28",
        1,
    )
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = tmp_path / "config.yaml"
    path.write_text(source)

    cfg = config.load(path)
    assert cfg.lora_rank == 64
    assert cfg.loss_fn == "ppo"
    assert cfg.loss_fn_config == {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}


def test_training_task_metadata_is_loaded_from_config(tmp_path):
    source = smoke_config("pi").path.read_text()
    source += '\ndisplay_name: neso-stage-1\ndescription: "Neso Stage 1 metadata"\n'
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = tmp_path / "config.yaml"
    path.write_text(source)
    cfg = config.load(path)
    assert cfg.display_name == "neso-stage-1"
    assert cfg.description == "Neso Stage 1 metadata"


def test_init_from_is_loaded_and_cannot_be_combined_with_resume(tmp_path):
    uri = "trio://run_jzqf7lk4ay5f/weights/rondo-step-000059-state"
    source = smoke_config("pi").path.read_text().replace("init_from: null", f"init_from: {uri}", 1)
    (tmp_path / "tasks.py").write_text("tasks = []\n")
    path = tmp_path / "config.yaml"
    path.write_text(source)
    assert config.load(path).init_from == uri

    path.write_text(source.replace("resume: null", "resume: runs/old", 1))
    with pytest.raises(ValueError, match="init_from and resume are mutually exclusive"):
        config.load(path)


async def test_a_new_run_creates_a_lora_trainer_a_run_dir_and_a_new_experiment(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    cfg = offline(smoke_config("pi"), 2)
    cfg.thinking = False
    cfg.model = "Qwen/Qwen3.8-27B"
    cfg.lora_rank = 64
    cfg.loss_fn = "ppo"
    cfg.loss_fn_config = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28}
    cfg.display_name = "neso-stage-1"
    cfg.description = "Neso Stage 1 smoke"
    cfg.save_every = 0  # 不按步存档：只有最后一步存一次
    trainer = FakeTrainer(tokenizer, [script, script], model_id=cfg.model)
    service = FakeService(trainer)
    monkeypatch.setattr(trio, "ServiceClient", lambda: service)
    steps = stub_rollout(monkeypatch, [1.0, 0.0])
    served = []
    monkeypatch.setattr(train, "serve", lambda shim, port=9000: served.append(shim))
    inits, _ = record_swanlab(monkeypatch)
    await train.main(cfg)

    assert service.created == [("lora", "Qwen/Qwen3.8-27B", 64)]
    assert service.created_metadata == [("neso-stage-1", "Neso Stage 1 smoke")]
    updates = [c[1:] for c in trainer.calls if c[0] == "forward_backward"]
    assert [loss_fn for _, loss_fn, _ in updates] == ["ppo"] * 2
    assert [loss_fn_config for _, _, loss_fn_config in updates] == [cfg.loss_fn_config] * 2
    assert [(shim.model, shim.thinking) for shim in served] == [(cfg.model, False)]
    [run_dir] = (tmp_path / "runs").iterdir()
    assert steps == [0, 1] and all((run_dir / f"step-{step:04d}").is_dir() for step in steps)
    assert [json.loads(line)["step"] for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()] == [1]
    assert inits == [{"config": cfg.path, "mode": "disabled", "project": "rondo-test"}]
    assert not swanlab.has_run()  # 训练结束，实验关掉了


async def test_a_new_run_loads_checkpoint_weights_without_resuming(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    cfg = offline(smoke_config("pi"), 1)
    cfg.init_from = "trio://run_jzqf7lk4ay5f/weights/rondo-step-000059-state"
    cfg.display_name = "neso-stage-2"
    cfg.description = "Initialize from Stage 1"
    trainer = FakeTrainer(tokenizer, [script])
    service = FakeService(trainer)
    monkeypatch.setattr(trio, "ServiceClient", lambda: service)
    steps = stub_rollout(monkeypatch, [1.0, 0.0])
    inits, _ = record_swanlab(monkeypatch)

    await train.main(cfg)

    assert service.created == [("init", cfg.init_from)]
    assert service.created_metadata == [("neso-stage-2", "Initialize from Stage 1")]
    assert steps == [0]
    [run_dir] = (tmp_path / "runs").iterdir()
    assert (run_dir / "step-0000").is_dir()
    assert [json.loads(line)["step"] for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()] == [0]
    assert inits == [{"config": cfg.path, "mode": "disabled", "project": "rondo-test"}]
    assert not swanlab.has_run()


async def test_a_new_run_rejects_a_different_remote_base_before_rollout(tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    cfg = offline(smoke_config("pi"), 1)
    cfg.model = "Qwen/Qwen3.8-27B"
    service = FakeService(FakeTrainer(tokenizer, [script]))  # 远端实际是 4B
    monkeypatch.setattr(trio, "ServiceClient", lambda: service)
    steps = stub_rollout(monkeypatch, [1.0])
    try:
        with pytest.raises(AssertionError, match="model mismatch: config=Qwen/Qwen3.8-27B"):
            await train.main(cfg)
    finally:
        swanlab.finish()
    assert steps == []


async def test_resuming_restores_the_last_checkpoint_and_continues_the_same_experiment(tokenizer, tmp_path, monkeypatch):
    old = tmp_path / "runs" / "20261127-120000"  # 上次跑到第 1 步存了档就中断了
    old.mkdir(parents=True)
    saved = [
        {"step": step, "weights": f"trio://checkpoint/rondo-step-{step:06d}-sampler", "state": f"trio://checkpoint/rondo-step-{step:06d}-state", "swanlab_id": "run0"}
        for step in (0, 1)
    ]
    (old / "checkpoints.jsonl").write_text("".join(json.dumps(line) + "\n" for line in saved))
    cfg = offline(smoke_config("pi"), 4)
    cfg.resume = str(old)
    cfg.display_name = "neso-stage-1-resume"
    cfg.description = "Resume Stage 1"
    service = FakeService(FakeTrainer(tokenizer, [script, script]))
    monkeypatch.setattr(trio, "ServiceClient", lambda: service)
    steps = stub_rollout(monkeypatch, [1.0, 0.0])
    inits, _ = record_swanlab(monkeypatch)
    await train.main(cfg)

    assert service.created == [("resume", "trio://checkpoint/rondo-step-000001-state")]
    assert service.created_metadata == [("neso-stage-1-resume", "Resume Stage 1")]
    assert steps == [2, 3]  # 从断点的下一步接着跑
    assert sorted(p.name for p in old.iterdir()) == ["checkpoints.jsonl", "step-0002", "step-0003"]  # 产物继续写进上次的目录
    assert [json.loads(line)["step"] for line in (old / "checkpoints.jsonl").read_text().splitlines()] == [0, 1, 2, 3]
    assert inits == [{"config": cfg.path, "resume": "must", "id": "run0", "mode": "disabled", "project": "rondo-test"}]


async def test_ctrl_c_marks_the_experiment_aborted_cancels_the_main_task_and_lets_the_cleanup_finish(tokenizer, tmp_path, monkeypatch):
    """Ctrl+C：SwanLab 先把实验标成 aborted，再轮到 train 装的 handler 取消 main 任务——session 的 finally 靠这个收容器。
    不交给 asyncio 和 SwanLab 默认那一套：进程带着"忽略 SIGINT"启动时（脚本里用 & 放到后台），它们不管事。"""
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    cfg = offline(smoke_config("pi"), 4)
    monkeypatch.setattr(trio, "ServiceClient", lambda: FakeService(FakeTrainer(tokenizer, [script])))
    monkeypatch.setattr(train, "serve", lambda shim, port=9000: None)
    entered, cleaning, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def hanging(cfg, shim, step, out_dir, position=0, picked=None):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await asyncio.sleep(0.2)  # 真的 session 在这里等 docker run 结束，才好关容器
            cleaned.set()

    monkeypatch.setattr(rollout, "run", hanging)
    task = asyncio.create_task(train.main(cfg))
    await entered.wait()
    run = swanlab.get_run()

    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)  # 此刻装的是 SwanLab 的 handler，它记着 train 的那个
    await cleaning.wait()
    assert task.cancelling() == 1 and run._state == "aborted" and not swanlab.has_run()
    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)  # 再按一次：此刻装的是 train 自己的 handler，不理
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


def test_cli_turns_the_cancellation_into_exit_code_130(monkeypatch):
    def cancelled(coroutine):
        coroutine.close()
        raise asyncio.CancelledError

    monkeypatch.setattr(train.asyncio, "run", cancelled)
    monkeypatch.setattr("sys.argv", ["rondo.train", str(smoke_config("pi").path)])
    with pytest.raises(SystemExit) as stop:
        train.cli()
    assert stop.value.code == 130
