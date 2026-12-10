"""rollout 端到端（离线）：假的 docker + 假的 harness + 假的 sampler，
把"开容器 → harness 和 shim 对话 → 评分 → 关容器 → 写轨迹"整条走一遍，六个 harness 各一次。"""

import asyncio
import io
import json
import re
import subprocess
import time
from pathlib import Path

import pytest
from PIL import Image

from pytrio_shim import multimodal
from pytrio_shim.shim import Shim, serve
from rondo import config, harness, rollout, trajectory
from samples import MODEL, THINKING, FakeSampler
from test_box import docker_calls

ROOT = Path(__file__).parents[1]
MODES = {"00": "solve", "01": "idle", "02": "crash", "03": "hang"}
WRITE = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\n/work/hello.txt\n</parameter>\n"
    "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>"
)
DONE = "Done. I created hello.txt."
TOOL_ERROR = "[Tool Error] permission denied"


def script(i: int, prompt: str) -> str:
    """假的模型：prompt 里还没有工具结果，就回一个写文件的工具调用；有了，就回一句话。"""
    return DONE if "<tool_response>" in prompt else WRITE


def sampler(tokenizer) -> FakeSampler:
    return FakeSampler(tokenizer, script)


def port(server) -> int:
    return server.servers[0].sockets[0].getsockname()[1]


def smoke_config(name: str):
    cfg = config.load(ROOT / "examples/smoke/config.yaml")
    cfg.harness, cfg.timeout = name, 2
    return cfg


@pytest.mark.parametrize("name", list(harness.RECIPES))
async def test_rollout_takes_each_session_from_container_to_reward(name, tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setenv("FAKE_AGENT_MODES", json.dumps(MODES))
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL, keep_requests=True)
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        sessions = sorted(await rollout.run(smoke_config(name), shim, 0, tmp_path / "out"), key=lambda s: s["sid"])
    finally:
        server.should_exit = True

    # 四个 session：做对了、没改动、harness 崩溃、卡死被杀。容器名带 rondo- 前缀：进程被强杀之后好把残留的容器找出来
    assert all(re.fullmatch(r"rondo-[0-9a-f]{6}-0000-00-0[0-3]", s["sid"]) for s in sessions)
    assert all(s["task"] == "hello" and s["harness"] == name for s in sessions)
    assert [(s["reward"], s["failed"], len(s["requests"])) for s in sessions] == [
        (1.0, None, 2),
        (0.0, None, 2),
        (1.0, "harness exited with code 3", 2),  # 崩了，但留下的改动是对的：照样评分
        (0.0, "timeout", 1),  # 超时的不评
    ]
    solve, idle, crash, hang = sessions

    # runs/<时间>/step-XXXX/ 里留下的东西：卡死的 session 没有 harness 输出，超时的 session 不评分
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    every = {"result.json", "trace.jsonl", "request.json"}
    assert names == sorted(
        [f"{s['sid']}.{kind}" for s in (solve, idle, crash) for kind in every | {"harness.jsonl", "test.txt"}]
        + [f"{hang['sid']}.{kind}" for kind in every]
    )
    out = tmp_path / "out"
    trace = [json.loads(line) for line in (out / f"{solve['sid']}.trace.jsonl").read_text().splitlines()]
    assert [(t["turn"], [c["name"] for c in t["tool_calls"]]) for t in trace] == [(1, ["write_file"]), (2, [])]
    assert trace[1]["text"] == THINKING + DONE and trace[0]["prompt_tokens"] < trace[1]["prompt_tokens"]
    result = json.loads((out / f"{solve['sid']}.result.json").read_text())
    assert result["turns"] == 2 and "requests" not in result
    assert json.loads((out / f"{solve['sid']}.harness.jsonl").read_text())["mode"] == "solve"
    recorded = (out / f"{idle['sid']}.request.json").read_text()  # 录下来的请求：harness 把工具结果带回来了
    assert TOOL_ERROR in recorded and '"stream": true' in recorded

    summary = rollout.stats(sessions)
    eval_seconds = summary.pop("rollout/eval_seconds")
    assert summary.pop("rollout/success_rate") == 0.5
    assert summary.pop("rollout/sampling_calls") == 7
    assert summary.pop("rollout/sampling_input_tokens") > 0
    assert summary.pop("rollout/sampling_output_tokens") > 0
    assert summary.pop("rollout/sampling_seconds") >= 0
    per_session = rollout.session_metrics(sessions)
    assert per_session[f"session/{solve['sid']}/success"] == 1.0
    assert per_session[f"session/{idle['sid']}/success"] == 0.0
    assert per_session[f"session/{crash['sid']}/failed"] == 1.0
    assert summary == {
        "rollout/sessions": 4,
        "rollout/failed": 2,
        "rollout/reward_mean": 0.5,
        "rollout/reward_std": 0.5,
        "rollout/zero_variance_groups": 0.0,
        "rollout/decision_turns_mean": 1.75,
        "rollout/compactions": 0,
        "rollout/context_segments": 4,
        "rollout/blocked_compactions": 0,
    }
    assert 0 <= eval_seconds < 60

    # 四个发过请求的 session 各接成一条链，一次都没断；advantage 是 reward 减组内均值 0.5
    data, metrics = trajectory.build(sessions, len(shim.tokenizer))
    assert len(data) == 4
    assert metrics["trajectory/chains"] == 4 and metrics["trajectory/breaks"] == 0
    assert metrics["trajectory/continuation_rate"] == 1.0
    assert sorted({a for d in data for a in d.loss_fn_inputs["advantages"].data}) == [-0.5, 0.0, 0.5]

    # 每个容器都关了（评分容器也关了），shim 里的 session 也都清了
    commands = [c[0] for c in docker_calls(tmp_path)]
    assert commands.count("run") == commands.count("rm") // 2 == 4  # 每个 session 关两次：自己的容器，和评分容器
    assert shim.sessions == {} and not any(fake_docker.iterdir())  # 一个容器都没留下


@pytest.mark.parametrize("name", list(harness.RECIPES))
async def test_each_harness_replays_tool_images_into_training(name, tokenizer, tmp_path, monkeypatch, fake_docker):
    class ImageProcessor:
        merge_size = 2

        def get_number_of_image_patches(self, height, width, images_kwargs):
            return 16

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    uri = multimodal.data_uri(buffer.getvalue(), "image/png")
    monkeypatch.setenv("FAKE_AGENT_IMAGE", uri)
    shim = Shim(
        sampler(tokenizer), tokenizer, model=MODEL,
        image_processor=ImageProcessor(), keep_requests=True,
    )
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    cfg = smoke_config(name)
    cfg.sessions_per_task = 1
    try:
        [session] = await rollout.run(cfg, shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    assert session["reward"] == 1.0 and len(session["requests"]) == 2
    first, second = session["requests"]
    assert uri.split(",", 1)[1] in json.dumps(second["body"])
    assert trajectory.linked(first, second)
    assert sum(image is not None for image in second["prompt_layout"]) == 1
    datum = trajectory.sequence(session["requests"], 0.5)
    assert sum(isinstance(chunk, multimodal.trio.ImageChunk) for chunk in datum.model_input.chunks) == 1
    assert len(datum.model_input) == len(datum.loss_fn_inputs["advantages"])


async def test_a_session_cut_by_the_turn_limit_is_still_scored(tokenizer, tmp_path, monkeypatch, fake_docker):
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL, max_turns=1)  # 第 2 次请求就被拒绝（HTTP 400），假 harness 当场崩掉
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        sessions = await rollout.run(smoke_config("codex"), shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    # 文件在第 1 轮之后就写好了：撞上限的 session 照样评分，结束的原因记的是"轮数上限"而不是崩溃
    assert [(s["reward"], s["failed"], len(s["requests"])) for s in sessions] == [(1.0, "turn limit", 1)] * 4
    assert rollout.stats(sessions)["rollout/failed"] == 4
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(  # harness 崩在打印之前，所以没有 harness.jsonl
        f"{s['sid']}.{kind}" for s in sessions for kind in ("result.json", "trace.jsonl", "harness.err", "test.txt")
    )
    assert not any(fake_docker.iterdir()) and shim.sessions == {}


async def test_a_step_whose_containers_cannot_start_stops_cleanly(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_RUN", "1")
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL)
    with pytest.raises(subprocess.CalledProcessError):
        await rollout.run(smoke_config("codex"), shim, 3, tmp_path / "out")
    assert shim.sessions == {}
    commands = [c[0] for c in docker_calls(tmp_path)]
    assert commands.count("run") == 4 and commands.count("rm") == 8


async def test_an_interrupted_rollout_waits_for_the_containers_being_started_and_removes_them(
    tokenizer, tmp_path, monkeypatch, fake_docker
):
    monkeypatch.setenv("FAKE_DOCKER_RUN_DELAY", "1")  # 四个 docker run 都还在路上的时候 Ctrl+C
    began = time.monotonic()
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL)
    task = asyncio.create_task(rollout.run(smoke_config("pi"), shim, 0, tmp_path / "out"))
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - began >= 1  # 取消没有立刻返回：等 docker run 跑完了

    calls = [c[0] for c in docker_calls(tmp_path)]
    assert calls.count("run") == 4 and calls.count("rm") == 8
    assert "run" not in calls[calls.index("rm") :]  # 每个 rm 都等到了 docker run 结束，所以容器一个都没留下
    assert not any(fake_docker.iterdir()) and shim.sessions == {}


def test_new_run_dir_is_stamped_with_the_time(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "ROOT", tmp_path)
    run_dir = rollout.new_run_dir()
    assert run_dir.parent == tmp_path / "runs"
    assert re.fullmatch(r"\d{8}-\d{6}", run_dir.name)

    taken = time.time()  # 接下来三秒的名字都被占了（同一秒里启动的另一次运行）：往后挪到第一个空着的秒
    for offset in range(3):
        (tmp_path / "runs" / time.strftime("%Y%m%d-%H%M%S", time.localtime(taken + offset))).mkdir(
            parents=True, exist_ok=True
        )
    assert rollout.new_run_dir().name == time.strftime("%Y%m%d-%H%M%S", time.localtime(taken + 3))



async def test_rollout_records_and_masks_a_compaction(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setenv("FAKE_AGENT_COMPACT", "1")
    cfg = smoke_config("codex")
    cfg.sessions_per_task = 1
    cfg.context_window, cfg.compact_token_limit, cfg.max_compactions = 65536, 57344, 1
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL, max_compactions=cfg.max_compactions)
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        [session] = await rollout.run(cfg, shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    assert (session["reward"], session["failed"]) == (1.0, None)
    assert (session["decision_turns"], session["compactions"], session["context_segments"]) == (2, 1, 2)
    assert session["blocked_compactions"] == 0 and len(session["requests"]) == 3
    assert not any(session["requests"][1]["response_train_mask"])
    trace = [json.loads(line) for line in (tmp_path / "out" / f"{session['sid']}.trace.jsonl").read_text().splitlines()]
    assert [row["is_compaction"] for row in trace] == [False, True, False]
    assert [row["decision_turn_id"] for row in trace] == [1, None, 2]
    assert [row["context_segment_id"] for row in trace] == [0, 0, 1]
    result = json.loads((tmp_path / "out" / f"{session['sid']}.result.json").read_text())
    assert (result["turns"], result["decision_turns"], result["compactions"]) == (3, 2, 1)
    summary = rollout.stats([session])
    assert summary["rollout/decision_turns_mean"] == 2
    assert summary["rollout/compactions"] == 1
    assert summary["rollout/context_segments"] == 2
    assert not any(fake_docker.iterdir()) and shim.sessions == {}


async def test_rollout_scores_existing_work_when_compaction_is_disabled(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setenv("FAKE_AGENT_COMPACT", "1")
    cfg = smoke_config("codex")
    cfg.sessions_per_task, cfg.max_compactions = 1, 0
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL, max_compactions=0)
    server = serve(shim, 0)
    monkeypatch.setattr(harness, "SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        [session] = await rollout.run(cfg, shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    assert (session["reward"], session["failed"]) == (1.0, "compaction limit")
    assert len(session["requests"]) == 1 and session["decision_turns"] == 1
    assert (session["compactions"], session["blocked_compactions"]) == (0, 1)
    assert rollout.stats([session])["rollout/blocked_compactions"] == 1
    assert not any(fake_docker.iterdir()) and shim.sessions == {}
