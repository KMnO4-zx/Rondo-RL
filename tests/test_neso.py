from types import SimpleNamespace

import pytest

from rondo import neso, trajectory
from test_trajectory import request, values


def test_trajectory_reward_combines_success_progress_and_efficiency():
    cfg = SimpleNamespace(progress_weight=0.5, efficiency_weight=0.05, efficiency_turn_budget=64)
    assert neso.trajectory_reward(True, 32, 0.8, cfg) == pytest.approx(1.425)
    assert neso.trajectory_reward(False, 32, 0.8, cfg) == pytest.approx(0.4)
    assert neso.trajectory_reward(True, 128, 0.8, cfg) == pytest.approx(1.4)


def test_turn_returns_include_progress_deltas_and_terminal_success():
    assert neso.turn_returns([0.1, 0.4, 0.2, 0.7], True, 0.5) == pytest.approx([1.3, 1.15, 1.25])
    assert neso.turn_returns([0.1, 0.4, 0.2, 0.7], False, 0.5) == pytest.approx([0.3, 0.15, 0.25])


def robot_session(sid, reward, history, success=True):
    turns = len(history) - 1
    requests = []
    prompt = [1]
    for turn in range(1, turns + 1):
        response = [turn + 1]
        requests.append(request(prompt, response) | {"decision_turn_id": turn})
        prompt = prompt + response + [20 + turn]
    return {
        "sid": sid, "task": "state-0", "reward": reward, "task_success": success,
        "decision_turns": turns, "progress_history": history, "requests": requests,
    }


def test_turn_advantage_still_trains_when_all_trajectory_rewards_are_equal():
    sessions = [robot_session("a", 1.4, [0, 1]), robot_session("b", 1.4, [0, 0.2, 0.8])]
    advantages = neso.group_advantages(sessions, 1.0, 0.01, 0.5)
    assert advantages[0] == pytest.approx([1.0])
    assert advantages[1] == pytest.approx([0.0, -1.0])

    segments, _ = trajectory.build_segments(sessions, 100, turn_advantage_weight=1.0)
    assert len(segments) == 2
    assert values(segments[0].datum, "advantages") == pytest.approx([1.0])
    assert values(segments[1].datum, "advantages") == pytest.approx([0.0, 0, -1.0])


def test_stage_three_can_use_only_normalized_trajectory_advantage():
    sessions = [robot_session("a", 1.4, [0, 1]), robot_session("b", 0.4, [0, 0])]
    first, second = neso.group_advantages(sessions, 0.0, 0.01, 0.5)
    assert first[0] == pytest.approx(1 / 2**0.5)
    assert second[0] == pytest.approx(-1 / 2**0.5)


def test_optimization_batches_keep_compact_segments_with_their_trajectory():
    sessions = [robot_session("a", 1.4, [0, 1]), robot_session("b", 0.4, [0, 0])]
    segments, _ = trajectory.build_segments(sessions, 100)
    extra = trajectory.TrajectorySegment("a", 1, 1, segments[0].datum)
    batches = trajectory.optimization_batches([segments[0], extra, segments[1]], 1)
    assert [[len(batch) for batch in batches]] == [[2, 1]]
    assert trajectory.optimization_batches(segments, None) == [[segment.datum for segment in segments]]
