import asyncio
import json

import pytest

from pytrio_shim.shim import Shim, serve
from rondo import robot, rollout
from samples import MODEL
from test_rollout import port, sampler, smoke_config


class FakeRobotSession:
    def __init__(self, sid, task, cfg, state):
        self.sid, self.state = sid, state

    async def start(self):
        return {"robot": {"url": "http://127.0.0.1:1/mcp", "headers": {"Authorization": "Bearer test"}}}

    async def before_request(self, is_compaction):
        assert not is_compaction

    async def finalize(self):
        turns = self.state.decision_turns
        history = [index / turns for index in range(turns + 1)]
        return {
            "outcome": {"metrics": {"task_progress": history[-1]}},
            "progress_history": history,
            "peak_progress": max(history),
            "task_success": True,
            "stagnated": False,
        }


async def test_high_concurrency_does_not_starve_robot_control_calls(tokenizer, tmp_path, monkeypatch, fake_docker):
    class BlockingRobotSession(FakeRobotSession):
        async def before_request(self, is_compaction):
            await asyncio.to_thread(lambda: None)

    monkeypatch.setattr(robot, "RobotSession", BlockingRobotSession)
    cfg = smoke_config("codex")
    cfg.sessions_per_task = 1
    cfg.concurrency = 40
    cfg.neso = {"simulator_python": "/usr/bin/python"}
    task = cfg.tasks[0] | {"robot": {
        "environment": "libero", "init_kwargs": {"task": 0}, "reset_kwargs": {"init_state": [0.0]},
        "objective": "place",
    }}
    cfg.tasks = [task]
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL)
    server = serve(shim, 0)
    monkeypatch.setattr("rondo.harness.SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        sessions = await asyncio.wait_for(
            rollout.run(cfg, shim, 0, tmp_path / "out", picked=[task] * 40), timeout=20
        )
    finally:
        server.should_exit = True

    assert len(sessions) == 40
    assert all(session["failed"] is None and session["decision_turns"] == 2 for session in sessions)


async def test_robot_rollout_records_progress_and_uses_the_neso_reward(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setattr(robot, "RobotSession", FakeRobotSession)
    cfg = smoke_config("codex")
    cfg.sessions_per_task = 1
    cfg.neso = {"simulator_python": "/usr/bin/python"}
    cfg.tasks = [cfg.tasks[0] | {"robot": {
        "environment": "libero", "init_kwargs": {"task": 0}, "reset_kwargs": {"init_state": [0.0]},
        "objective": "place",
    }}]
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL)
    server = serve(shim, 0)
    monkeypatch.setattr("rondo.harness.SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        [session] = await rollout.run(cfg, shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    assert session["failed"] is None and session["decision_turns"] == 2
    assert session["progress_history"] == [0, 0.5, 1]
    assert session["task_success"] is True and session["peak_progress"] == 1
    assert session["reward"] == pytest.approx(1.5 + 0.05 * (1 - 2 / 64))
    assert json.loads((tmp_path / "out" / f"{session['sid']}.outcome.json").read_text())["task_success"] is True
    assert rollout.stats([session])["rollout/success_rate"] == 1
    assert not any(fake_docker.iterdir()) and shim.sessions == {}


async def test_robot_rollout_timeout_retains_progress_without_success_reward(tokenizer, tmp_path, monkeypatch, fake_docker):
    monkeypatch.setattr(robot, "RobotSession", FakeRobotSession)
    monkeypatch.setenv("FAKE_AGENT_MODES", json.dumps({"00": "hang"}))
    cfg = smoke_config("codex")
    cfg.sessions_per_task = 1
    cfg.neso = {"simulator_python": "/usr/bin/python"}
    cfg.tasks = [cfg.tasks[0] | {"robot": {
        "environment": "libero", "init_kwargs": {"task": 0}, "reset_kwargs": {"init_state": [0.0]},
        "objective": "place",
    }}]
    shim = Shim(sampler(tokenizer), tokenizer, model=MODEL)
    server = serve(shim, 0)
    monkeypatch.setattr("rondo.harness.SHIM", f"http://127.0.0.1:{port(server)}")
    try:
        [session] = await rollout.run(cfg, shim, 0, tmp_path / "out")
    finally:
        server.should_exit = True

    assert session["failed"] == "timeout"
    assert session["task_success"] is False
    assert session["progress_history"] == [0, 1]
    assert session["reward"] == pytest.approx(0.5)
