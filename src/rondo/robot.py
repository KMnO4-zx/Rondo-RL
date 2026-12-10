"""宿主机侧的 Neso 容器控制：启动 worker、登记决策轮、取回 privileged outcome。"""

import asyncio
import json
import shlex
from pathlib import Path

from fastapi import HTTPException

from rondo import box

SOURCE = Path(__file__).resolve().parents[1]
CONTAINER_SOURCE = "/opt/rondo-src"
READY = "/tmp/rondo-robot-ready.json"
CONFIG = "/tmp/rondo-robot.json"
LOG = "/tmp/rondo-robot-worker.log"


def mounts() -> list[tuple[Path, str]]:
    return [(SOURCE, CONTAINER_SOURCE)]


class RobotSession:
    def __init__(self, sid: str, task: dict, cfg, state):
        assert cfg.neso and cfg.neso.get("simulator_python")
        assert cfg.harness == "codex"
        self.sid, self.task, self.cfg, self.state = sid, task, cfg, state
        self.ready = None
        self.finalized = None

    async def start(self) -> dict:
        neso = self.cfg.neso
        source = neso.get("source", "/opt/neso")
        libero_source = neso.get("libero_source", "/opt/LIBERO")
        timeout = neso.get("startup_timeout", 300)
        configuration = {
            "sid": self.sid,
            "task": self.task["robot"],
            "simulator_python": neso["simulator_python"],
            "tool_timeout": neso.get("tool_timeout", 300),
            "progress_stagnation_limit": self.cfg.progress_stagnation_limit,
        }
        python_path = f"{CONTAINER_SOURCE}:{source}:{libero_source}"
        command = f"""cat > {CONFIG}
nohup env PYTHONPATH={shlex.quote(python_path)} {shlex.quote(neso['simulator_python'])} -m rondo.robot_worker --config {CONFIG} --ready {READY} >{LOG} 2>&1 </dev/null &
worker_pid=$!
for _ in $(seq 1 {timeout}); do
  test -f {READY} && cat {READY} && exit 0
  kill -0 "$worker_pid" 2>/dev/null || {{ cat {LOG}; exit 1; }}
  sleep 1
done
cat {LOG}
exit 1
"""
        code, out, err, timed_out = await asyncio.to_thread(
            box.run, self.sid, command, timeout + 10, json.dumps(configuration)
        )
        assert not timed_out and code == 0, f"Neso worker startup failed: {out}{err}"
        self.ready = json.loads(out)
        assert self.call("health")["healthy"]
        return self.ready["mcp"]

    def call(self, operation: str, **arguments) -> dict:
        assert self.ready is not None
        command = (
            f"env PYTHONPATH={CONTAINER_SOURCE} {shlex.quote(self.cfg.neso['simulator_python'])} "
            f"-m rondo.robot_worker --client {READY}"
        )
        code, out, err, timed_out = box.run(
            self.sid, command, self.cfg.neso.get("tool_timeout", 300) + 10,
            json.dumps({"operation": operation, **arguments}),
        )
        assert not timed_out and code == 0, f"Neso control {operation} failed: {out}{err}"
        return json.loads(out)

    async def before_request(self, is_compaction: bool) -> None:
        if is_compaction:
            return
        turn_id = self.state.decision_turns + 1
        result = await asyncio.to_thread(self.call, "begin_turn", turn_id=turn_id)
        if not result["started"]:
            self.state.stagnated = True
            raise HTTPException(400, f"session {self.sid} made no new progress for {result['stale_turns']} turns")

    async def finalize(self) -> dict:
        if self.finalized is None:
            self.finalized = await asyncio.to_thread(
                self.call, "finalize", decision_turns=self.state.decision_turns
            )
        return self.finalized
