"""Neso 的树结构课程：不同初始状态达标后解锁父节点，非根节点到阈值退休。"""

import json
import random
from pathlib import Path
from statistics import mean


class Curriculum:
    def __init__(self, tasks: list[dict], options: dict):
        self.options = {
            "success_threshold": options.get("success_threshold", 0.25),
            "unlock_count": options.get("unlock_count", 2),
            "retire_count": options.get("retire_count", 5),
            "seed": options.get("seed", 0),
        }
        assert 0 <= self.options["success_threshold"] < 1
        assert 1 <= self.options["unlock_count"] < self.options["retire_count"]
        self.tasks = {task["id"]: task for task in tasks}
        assert len(self.tasks) == len(tasks)
        self.by_node: dict[str, list[str]] = {}
        self.children: dict[str, tuple[str, ...]] = {}
        for task in tasks:
            node = task["curriculum_node"]
            children = tuple(task.get("curriculum_children", ()))
            assert self.children.setdefault(node, children) == children
            self.by_node.setdefault(node, []).append(task["id"])
        child_nodes = {child for children in self.children.values() for child in children}
        assert child_nodes < set(self.by_node)
        self.roots = set(self.by_node) - child_nodes
        assert self.roots
        for node in set(self.by_node) - self.roots:
            assert len(self.by_node[node]) >= self.options["retire_count"], (
                f"curriculum node {node} needs at least retire_count distinct initial states"
            )
        self.qualified: set[str] = set()
        self.attempted: set[str] = set()

    def count(self, node: str) -> int:
        return sum(task in self.qualified for task in self.by_node[node])

    def unlocked(self, node: str) -> bool:
        return all(self.count(child) >= self.options["unlock_count"] for child in self.children[node])

    def eligible(self) -> list[str]:
        return sorted(
            node for node in self.by_node
            if self.unlocked(node) and (node in self.roots or self.count(node) < self.options["retire_count"])
        )

    def pick(self, count: int, step: int) -> list[dict]:
        rng = random.Random(f"{self.options['seed']}:{step}")
        nodes = self.eligible()
        assert nodes
        rng.shuffle(nodes)
        pools: dict[str, list[str]] = {}
        picked = []
        for index in range(count):
            node = nodes[index % len(nodes)]
            if node in self.roots:
                picked.append(self.tasks[rng.choice(self.by_node[node])])
                continue
            if not pools.get(node):
                candidates = [task for task in self.by_node[node] if task not in self.qualified]
                fresh = [task for task in candidates if task not in self.attempted]
                retries = [task for task in candidates if task in self.attempted]
                rng.shuffle(fresh)
                rng.shuffle(retries)
                # 新初态优先；全部候选用完后才开始下一轮，避免可避免的重复。
                pools[node] = fresh + retries
                assert pools[node], f"curriculum node {node} has no unqualified initial states"
            task = pools[node].pop(0)
            self.attempted.add(task)
            picked.append(self.tasks[task])
        return picked

    def record(self, sessions: list[dict]) -> int:
        groups: dict[str, list[bool]] = {}
        for session in sessions:
            groups.setdefault(session["task"], []).append(session["task_success"])
        before = len(self.qualified)
        for task, outcomes in groups.items():
            if mean(outcomes) > self.options["success_threshold"]:
                self.qualified.add(task)
        return len(self.qualified) - before

    def state(self) -> dict:
        return {
            "schema": "rondo-neso-curriculum-v1",
            "options": self.options,
            "tasks": {node: sorted(tasks) for node, tasks in sorted(self.by_node.items())},
            "qualified_tasks": sorted(self.qualified),
            "attempted_tasks": sorted(self.attempted),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state(), ensure_ascii=False, indent=2) + "\n")

    def metrics(self) -> dict:
        return {
            "curriculum/eligible_nodes": len(self.eligible()),
            "curriculum/qualified_samples": len(self.qualified),
            "curriculum/root_unlocked": mean(self.unlocked(root) for root in self.roots),
        }

    @classmethod
    def load(cls, tasks: list[dict], options: dict, path) -> "Curriculum":
        path = Path(path)
        if path.is_dir():
            path = path / "curriculum.json"
        state = json.loads(path.read_text())
        curriculum = cls(tasks, options)
        assert state["schema"] == "rondo-neso-curriculum-v1"
        assert state["options"] == curriculum.options
        assert state["tasks"] == {node: sorted(rows) for node, rows in sorted(curriculum.by_node.items())}
        curriculum.qualified = set(state["qualified_tasks"])
        # 旧状态没有 attempted_tasks，至少保留已合格样本的尝试记录。
        curriculum.attempted = set(state.get("attempted_tasks", state["qualified_tasks"]))
        return curriculum
