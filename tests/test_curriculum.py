import json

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
