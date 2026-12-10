"""在 Neso LIBERO 镜像内生成替代训练池，不依赖作者未公开的 1,500 个状态。

PYTHONPATH=/opt/neso:/opt/LIBERO /opt/neso/.venv/bin/python generate_tasks.py \
  --neso-source /opt/neso --task-indices 0 --per-category 8 --output tasks.jsonl
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

NESO_REVISION = "d0c7587bb7fcb87f35763e71c6cdf234fdb729c6"
LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
CATEGORIES = {"full": "place", "picking": "lift", "placing": "place"}


def digest(state) -> str:
    payload = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def construct_placing(environment, runtime, rng) -> None:
    import math
    import numpy as np
    from neso.environments.mcp.adapter import BaseFrameEnvironment
    from neso.environments.mcp.control import EEFControl
    from neso.environments.tasks.core import GenerationError, compute_progress
    from neso.environments.tasks.libero.common import gripper_closing_axis

    control = EEFControl(BaseFrameEnvironment(environment, "Libero"))
    _, bowl, _ = runtime._positions()
    rim = runtime.references.rims[runtime.target]
    axis = gripper_closing_axis(runtime.native)
    obj = runtime.native.get_object(runtime.target)
    rotation = np.asarray(runtime.native.sim.data.get_body_xmat(obj.root_body)).reshape(3, 3)
    angle = math.atan2(axis[1], axis[0]) - math.atan2(rotation[1, 0], rotation[0, 0])
    angle += rng.uniform(-0.1, 0.1)
    point = rim.target_center + np.array([rim.radius * math.cos(angle), rim.radius * math.sin(angle), 0.0])
    target = bowl + rotation @ point - environment.get_robot_base_position()
    orientation = control.state_dict(environment.get_state())["eef_rotation_deg"]

    def move(position):
        result = control.move_to({"eef_position": np.asarray(position).tolist(), "eef_rotation_deg": orientation})
        if result["error"] is not None:
            raise GenerationError(result["error"])

    move(target + np.array([0, 0, 0.08]))
    control.set_gripper({"gripper": "open"})
    move(target)
    control.set_gripper({"gripper": "close"})
    move(target + np.array([0, 0, 0.16]))
    progress = compute_progress(runtime.task, runtime.observe(), objective="lift")
    if not progress.nodes["lift"].satisfied:
        raise GenerationError("EEF construction did not produce a verified bilateral lift")


def generate(args) -> None:
    sys.path.insert(0, str(args.neso_source))
    import numpy as np
    from neso.environments.backends.libero import Libero
    from neso.environments.tasks.core import GenerationError

    templates = json.loads((args.neso_source / "configs/prompt_templates.json").read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stream = args.output.open("w")
    row_count = 0
    manifest = {"schema": "rondo-neso-replacement-pool-v1"}
    states = []
    cache_path = args.output.with_name("tasks.eval-hashes.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {
        "libero_revision": LIBERO_REVISION, "hashes": {},
    }
    assert cache["libero_revision"] == LIBERO_REVISION
    for task_index in args.task_indices:
        environment = Libero(task=task_index, suite="libero_spatial")
        try:
            if str(task_index) in cache["hashes"]:
                evaluation_hashes = set(cache["hashes"][str(task_index)])
            else:
                evaluation_hashes = set()
                for preset in range(50):
                    environment.configure_task(objective="place")
                    environment.reset(init_state=preset)
                    evaluation_hashes.add(digest(environment.env.get_sim_state().tolist()))
                    if (preset + 1) % 10 == 0:
                        print(f"task {task_index}: hashed {preset + 1}/50 evaluation states", flush=True)
                cache["hashes"][str(task_index)] = sorted(evaluation_hashes)
                cache_path.write_text(json.dumps(cache, indent=2) + "\n")
            for category, objective in CATEGORIES.items():
                produced = 0
                for index in range(args.per_category):
                    if index % len(args.task_indices) != args.task_indices.index(task_index):
                        continue
                    preset = (index // len(args.task_indices)) % 50
                    for attempt in range(20):
                        try:
                            environment.configure_task(objective="place")
                            result = environment.reset(init_state=(preset + attempt) % 50)
                            assert result["error"] is None
                            runtime = environment._task_evaluator.runtime
                            rng = random.Random(f"{args.seed}:{category}:{task_index}:{index}:{attempt}")
                            if category == "placing":
                                construct_placing(environment, runtime, rng)
                            else:
                                # 用小幅物理动作扰动机器人初始姿态，不伪造物体状态。
                                delta = np.array([rng.uniform(-0.005, 0.005) for _ in range(3)])
                                for _ in range(10):
                                    runtime._step(delta, -1.0)
                            snapshot = runtime.capture()
                        except GenerationError as error:
                            print(f"retry spatial-{task_index:02d}/{category}/{index}/{attempt}: {error}", flush=True)
                            continue
                        reset_kwargs = runtime.episode_reset(snapshot)
                        reset_kwargs["gripper_target"] = 0.0 if category == "placing" else 1.0
                        state_hash = digest(snapshot.payload["sim_state"])
                        if state_hash not in evaluation_hashes:
                            break
                    else:
                        raise RuntimeError(f"Could not generate a non-evaluation state for {task_index}/{category}/{index}")

                    environment.configure_task(objective=objective)
                    checked = environment.reset(**reset_kwargs)
                    assert checked["error"] is None and checked["state_error"] is None
                    assert not checked["task_success"] and not checked.get("task_failure")
                    initial_progress = checked["metrics"]["task_progress"]
                    assert 0 <= initial_progress < 1
                    runtime = environment._task_evaluator.runtime
                    description = (
                        runtime.task.instruction if category == "full"
                        else runtime.task.node(objective).describe(runtime.observe(), True)
                    )
                    identity = json.dumps([args.seed, row_count, description], ensure_ascii=False).encode()
                    template = templates[int.from_bytes(hashlib.sha256(identity).digest()[:8], "big") % len(templates)]
                    node = f"spatial-{task_index:02d}/{category}"
                    task_id = f"{node.replace('/', '-')}-{index:04d}"
                    row = {
                        "id": task_id,
                        "instruction": template.format(task=description),
                        "image": args.image,
                        "repo": "/work",
                        "setup": "mkdir -p /work",
                        "robot": {
                            "environment": "libero",
                            "init_kwargs": {"suite": "libero_spatial", "task": task_index},
                            "reset_kwargs": reset_kwargs,
                            "objective": objective,
                            "max_actions": 200,
                        },
                        "curriculum_node": node,
                        **({"curriculum_children": [
                            f"spatial-{task_index:02d}/picking", f"spatial-{task_index:02d}/placing",
                        ]} if category == "full" else {}),
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    row_count += 1
                    states.append({
                        "id": task_id, "category": category, "task_index": task_index,
                        "state_sha256": state_hash, "initial_progress": initial_progress,
                        "physical_generation_validated": True, "evaluation_state": False,
                    })
                    print(f"{task_id}: initial_progress={initial_progress:.6f}", flush=True)
                    produced += 1
                assert produced == args.per_category // len(args.task_indices) + int(
                    args.per_category % len(args.task_indices) > args.task_indices.index(task_index)
                )
            manifest.setdefault("evaluation_hashes", {})[str(task_index)] = sorted(evaluation_hashes)
        finally:
            environment.close()

    manifest |= {
        "source": "Self-built replacement pool; not the Neso authors' original 1,500 training states",
        "neso_revision": NESO_REVISION,
        "libero_revision": LIBERO_REVISION,
        "image": args.image,
        "seed": args.seed,
        "counts": {category: sum(row["category"] == category for row in states) for category in CATEGORIES},
        "states": states,
    }
    stream.close()
    args.output.with_name("tasks.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neso-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", default="rondo/neso-libero:d0c7587")
    parser.add_argument("--task-indices", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--per-category", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    assert args.task_indices and len(set(args.task_indices)) == len(args.task_indices)
    assert all(0 <= index < 10 for index in args.task_indices)
    assert args.per_category >= len(args.task_indices), "give every selected curriculum tree at least one state"
    assert not args.output.exists(), "output must be a new JSON file"
    generate(args)


if __name__ == "__main__":
    main()
