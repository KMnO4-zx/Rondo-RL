import asyncio
import json
import sys
import types
import urllib.request

import pytest

from rondo import robot_worker
from rondo.robot_worker import Episode


class FakeWorker:
    def __init__(self):
        self.progress = 0.1
        self.peak = None
        self.turns = []

    async def get_progress(self):
        return {"metrics": {"task_progress": self.progress}} | (
            {"peak_progress": self.peak} if self.peak is not None else {}
        )

    async def begin_turn(self, turn_id):
        self.turns.append(turn_id)

    async def finalize(self, include_process_rewards=False):
        assert include_process_rewards
        return {
            "metrics": {"task_progress": self.progress},
            "task_success": True,
            "process_rewards": [],
        } | ({"peak_progress": self.peak} if self.peak is not None else {})


async def test_turn_boundaries_include_empty_turns_and_stop_after_stagnation():
    worker = FakeWorker()
    episode = Episode(worker, stagnation_limit=2)
    await episode.start()

    assert (await episode.begin_turn(1))["started"]
    assert (await episode.begin_turn(2))["stale_turns"] == 1  # 第一轮没有 action，progress 不变
    worker.progress = 0.4
    assert (await episode.begin_turn(3))["stale_turns"] == 0
    assert (await episode.begin_turn(4))["stale_turns"] == 1
    stopped = await episode.begin_turn(5)
    assert not stopped["started"] and stopped["stale_turns"] == 2
    assert worker.turns == [1, 2, 3, 4]  # 被停滞规则拒绝的第 5 轮没有开始，也没有采样

    result = await episode.finalize(4)
    assert result["progress_history"] == [0.1, 0.1, 0.4, 0.4, 0.4]
    assert result["decision_turns"] == 4 and result["stagnated"]
    assert result["task_success"] is False  # 停滞终止没有成功奖励，但保留 peak/final progress
    assert result["peak_progress"] == pytest.approx(0.4)


async def test_finalize_seals_the_last_decision_turn():
    worker = FakeWorker()
    episode = Episode(worker)
    await episode.start()
    await episode.begin_turn(1)
    worker.progress = 0.3
    await episode.begin_turn(2)
    worker.progress = 0.8
    result = await episode.finalize(2)
    assert result["progress_history"] == [0.1, 0.3, 0.8]
    assert result["task_success"] is True


async def test_finalize_discards_a_turn_whose_sampling_failed():
    worker = FakeWorker()
    episode = Episode(worker)
    await episode.start()
    await episode.begin_turn(1)
    worker.progress = 0.3
    await episode.begin_turn(2)  # 已登记，但 shim 采样失败，没有第二个 decision turn
    result = await episode.finalize(1)
    assert result["decision_turns"] == 1
    assert result["progress_history"] == [0.1, 0.3]


async def test_control_server_runs_from_ready_to_graceful_close(tmp_path, monkeypatch):
    class ServiceWorker(FakeWorker):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.closed = False

        async def start_service(self):
            return {"mcp_url": "http://127.0.0.1:18002/mcp", "mcp_token": "robot-token"}

        def _check_running(self):
            assert not self.closed

        async def close(self):
            self.closed = True

    module = types.ModuleType("neso.environments.worker")
    module.EnvironmentWorker = ServiceWorker
    monkeypatch.setitem(sys.modules, "neso", types.ModuleType("neso"))
    monkeypatch.setitem(sys.modules, "neso.environments", types.ModuleType("neso.environments"))
    monkeypatch.setitem(sys.modules, "neso.environments.worker", module)
    ready = tmp_path / "ready.json"
    serving = asyncio.create_task(robot_worker.serve({
        "sid": "test", "task": {}, "simulator_python": sys.executable,
        "tool_timeout": 2, "progress_stagnation_limit": 20,
    }, ready))
    try:
        for _ in range(100):
            if ready.exists():
                break
            await asyncio.sleep(0.02)
        assert ready.exists()
        endpoint = json.loads(ready.read_text())

        async def call(operation, **arguments):
            def request():
                message = urllib.request.Request(
                    endpoint["control_url"], data=json.dumps({"operation": operation, **arguments}).encode(),
                    headers={"Authorization": "Bearer " + endpoint["control_token"]},
                )
                with urllib.request.urlopen(message, timeout=endpoint["control_timeout"]) as response:
                    return json.loads(response.read())
            return await asyncio.to_thread(request)

        assert (await call("health"))["healthy"]
        assert (await call("begin_turn", turn_id=1))["started"]
        assert (await call("finalize", decision_turns=1))["task_success"]
        assert (await call("close"))["closed"]
        await asyncio.wait_for(serving, 2)
    finally:
        if not serving.done():
            serving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await serving


async def test_simulator_peak_is_used_for_reward_and_stagnation():
    worker = FakeWorker()
    episode = Episode(worker, stagnation_limit=1)
    await episode.start()
    await episode.begin_turn(1)
    worker.progress, worker.peak = 0.1, 0.9  # turn 内到过 0.9，决策边界又回到 0.1
    started = await episode.begin_turn(2)
    assert started["started"] and started["stale_turns"] == 0
    result = await episode.finalize(2)
    assert result["progress_history"] == [0.1, 0.1, 0.1]
    assert result["peak_progress"] == 0.9
