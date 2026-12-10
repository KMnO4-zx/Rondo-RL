"""容器内的 Neso worker：公开 robot MCP，私有接口只供 Rondo 宿主机归因进度。"""

import argparse
import asyncio
import json
import secrets
import sys
import urllib.request
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route


class Episode:
    def __init__(self, worker, stagnation_limit=None):
        self.worker = worker
        self.stagnation_limit = stagnation_limit
        self.progress = []
        self.current_turn = 0
        self.running_peak = None
        self.stale = 0
        self.stagnated = False
        self.finalized = None
        self.server = None

    @staticmethod
    def value(state) -> float:
        progress = state["metrics"]["task_progress"]
        assert 0 <= progress <= 1
        return float(progress)

    async def start(self):
        state = await self.worker.get_progress()
        self.progress = [self.value(state)]
        self.running_peak = state.get("peak_progress") or self.progress[0]

    def result(self) -> dict:
        return {
            "progress_history": self.progress,
            "decision_turns": self.current_turn,
            "stagnated": self.stagnated,
        }

    def stale_turns(self) -> int:
        return self.stale

    async def begin_turn(self, turn_id: int) -> dict:
        assert turn_id == self.current_turn + 1
        assert not self.stagnated and self.finalized is None
        if turn_id > 1:
            state = await self.worker.get_progress()
            self.progress.append(self.value(state))
            peak = state.get("peak_progress") or self.progress[-1]
            if peak > self.running_peak:
                self.running_peak, self.stale = peak, 0
            else:
                self.stale += 1
        if self.stagnation_limit is not None and self.stale_turns() >= self.stagnation_limit:
            self.stagnated = True
            return self.result() | {"started": False, "stale_turns": self.stale_turns()}
        await self.worker.begin_turn(turn_id)
        self.current_turn = turn_id
        return self.result() | {"started": True, "stale_turns": self.stale_turns()}

    async def finalize(self, decision_turns: int) -> dict:
        if self.finalized is not None:
            assert decision_turns == self.current_turn
            return self.finalized
        assert 0 <= self.current_turn - decision_turns <= 1
        self.current_turn = decision_turns  # 采样失败的已登记 turn 没有进入轨迹
        outcome = await self.worker.finalize(include_process_rewards=True)
        if len(self.progress) == self.current_turn:
            self.progress.append(self.value(outcome))
        assert len(self.progress) == self.current_turn + 1
        peak = outcome.get("peak_progress")
        self.finalized = self.result() | {
            "outcome": outcome,
            "peak_progress": max(self.progress + ([] if peak is None else [peak])),
            "task_success": bool(outcome["task_success"]) and not self.stagnated,
        }
        return self.finalized


async def serve(config: dict, ready_path: Path) -> None:
    from neso.environments.worker import EnvironmentWorker

    worker = EnvironmentWorker(
        config["task"], config["sid"], bind_host="127.0.0.1", public_host="127.0.0.1",
        simulator_python=config["simulator_python"],
    )
    endpoint = await worker.start_service()
    episode = Episode(worker, config.get("progress_stagnation_limit"))
    await episode.start()
    token = secrets.token_urlsafe(32)

    async def control(request: Request):
        if not secrets.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        message = await request.json()
        operation = message["operation"]
        if operation == "begin_turn":
            result = await episode.begin_turn(message["turn_id"])
        elif operation == "finalize":
            result = await episode.finalize(message["decision_turns"])
        elif operation == "health":
            worker._check_running()
            result = episode.result() | {"healthy": True}
        elif operation == "close":
            result = {"closed": True}
            episode.server.should_exit = True
        else:
            raise ValueError(f"unknown control operation: {operation}")
        return JSONResponse(result)

    app = Starlette(routes=[Route("/control", control, methods=["POST"])])
    config_uvicorn = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config_uvicorn)
    episode.server = server
    socket = config_uvicorn.bind_socket()
    serving = asyncio.create_task(server.serve(sockets=[socket]))
    while not server.started:
        if serving.done():
            await serving
        await asyncio.sleep(0.05)
    control_url = f"http://127.0.0.1:{socket.getsockname()[1]}/control"
    ready_path.write_text(json.dumps({
        "mcp": {
            "robot": {
                "url": endpoint["mcp_url"],
                "headers": {"Authorization": "Bearer " + endpoint["mcp_token"]},
                "required": True,
                "startup_timeout_sec": 120,
                "tool_timeout_sec": config.get("tool_timeout", 300),
                "default_tools_approval_mode": "approve",
            }
        },
        "control_url": control_url,
        "control_token": token,
        "control_timeout": config.get("tool_timeout", 300),
        "initial_progress": episode.progress[0],
    }))
    try:
        await serving
    finally:
        await worker.close()


def client(ready_path: Path) -> None:
    ready = json.loads(ready_path.read_text())
    request = urllib.request.Request(
        ready["control_url"], data=json.dumps(json.load(sys.stdin)).encode(),
        headers={"Authorization": "Bearer " + ready["control_token"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=ready["control_timeout"]) as response:
        print(response.read().decode(), end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--ready", type=Path)
    args = parser.parse_args()
    if args.client:
        client(args.client)
        return
    assert args.config and args.ready
    asyncio.run(serve(json.loads(args.config.read_text()), args.ready))


if __name__ == "__main__":
    main()
