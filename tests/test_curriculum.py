import json
from collections import Counter

from rondo.curriculum import Curriculum


def tasks():
    rows = []
    for node in ("pick", "place"):
        for index in range(5):
            rows.append({"id": f"{node}-{index}", "curriculum_node": node})
    rows.append({"id": "full-0", "curriculum_node": "full", "curriculum_children": ["pick", "place"]})
    return rows


def outcomes(task, successes):
    return [{"task": task, "task_success": index < successes} for index in range(8)]


def test_curriculum_unlocks_parents_retires_children_and_round_trips(tmp_path):
    course = Curriculum(tasks(), {"seed": 7})
    assert course.eligible() == ["pick", "place"]
    assert len(course.pick(12, 0)) == 12

    # 阈值是严格大于 0.25：2/8 不算达标，3/8 才算。
    assert course.record(outcomes("pick-0", 2)) == 0
    assert course.record(outcomes("pick-0", 3)) == 1
    assert course.record(outcomes("pick-0", 8)) == 0  # 同一初始状态不重复计数
    course.record(outcomes("pick-1", 3) + outcomes("place-0", 3) + outcomes("place-1", 3))
    assert course.unlocked("full")
    assert course.eligible() == ["full", "pick", "place"]

    for node in ("pick", "place"):
        for index in range(2, 5):
            course.record(outcomes(f"{node}-{index}", 8))
    assert course.eligible() == ["full"]
    assert {task["id"] for task in course.pick(8, 3)} == {"full-0"}  # 根节点有放回

    path = tmp_path / "curriculum.json"
    course.save(path)
    restored = Curriculum.load(tasks(), {"seed": 7}, path)
    assert restored.state() == course.state()
    assert restored.eligible() == ["full"]
    assert json.loads(path.read_text())["options"]["success_threshold"] == 0.25


def test_non_root_sampling_balances_nodes_and_prioritizes_new_states():
    course = Curriculum(tasks(), {"seed": 7})
    first = course.pick(6, 0)
    second = course.pick(4, 1)

    assert Counter(task["curriculum_node"] for task in first) == {"pick": 3, "place": 3}
    assert Counter(task["curriculum_node"] for task in second) == {"pick": 2, "place": 2}
    assert len({task["id"] for task in first + second}) == 10

    course.record(outcomes("pick-0", 3) + outcomes("place-0", 3))
    retries = course.pick(10, 2)
    assert Counter(task["curriculum_node"] for task in retries) == {"pick": 5, "place": 5}
    for node in ("pick", "place"):
        ids = {task["id"] for task in retries if task["curriculum_node"] == node}
        assert ids == {f"{node}-{index}" for index in range(1, 5)}


def test_attempted_states_round_trip_and_legacy_state_remains_loadable(tmp_path):
    course = Curriculum(tasks(), {"seed": 7})
    first = course.pick(2, 0)
    path = tmp_path / "curriculum.json"
    course.save(path)

    restored = Curriculum.load(tasks(), {"seed": 7}, path)
    second = restored.pick(2, 1)
    assert {task["id"] for task in first}.isdisjoint(task["id"] for task in second)

    legacy_state = json.loads(path.read_text())
    del legacy_state["attempted_tasks"]
    path.write_text(json.dumps(legacy_state))
    legacy = Curriculum.load(tasks(), {"seed": 7}, path)
    assert legacy.state()["attempted_tasks"] == []
    assert len(legacy.pick(2, 2)) == 2


def test_curriculum_requires_enough_distinct_states_for_retirement():
    rows = [
        {"id": "only", "curriculum_node": "pick"},
        {"id": "full", "curriculum_node": "full", "curriculum_children": ["pick"]},
    ]
    try:
        Curriculum(rows, {})
    except AssertionError as error:
        assert "retire_count" in str(error)
    else:
        raise AssertionError("expected an insufficient-pool assertion")
