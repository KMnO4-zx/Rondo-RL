"""Neso 论文 Eq. (1)–(4)：轨迹奖励、逐 turn Monte Carlo return 与组内标准化。"""

from statistics import mean, stdev


def trajectory_reward(success: bool, turns: int, progress: float, cfg) -> float:
    efficiency = float(success) * (1 - min(turns / cfg.efficiency_turn_budget, 1))
    return float(success) + cfg.progress_weight * progress + cfg.efficiency_weight * efficiency


def turn_returns(progress_history: list[float], success: bool, progress_weight: float) -> list[float]:
    assert len(progress_history) >= 1
    turns = len(progress_history) - 1
    rewards = [
        progress_weight * (after - before) + float(turn + 1 == turns and success)
        for turn, (before, after) in enumerate(zip(progress_history, progress_history[1:]))
    ]
    return [sum(rewards[index:]) for index in range(turns)]


def normalized(values: list[float], floor: float) -> tuple[float, float]:
    center = mean(values)
    scale = max(stdev(values), floor) if len(values) > 1 else floor
    return center, scale


def group_advantages(
    sessions: list[dict], turn_weight: float, std_floor: float, progress_weight: float,
) -> list[list[float]]:
    """同一初始状态的一组轨迹；返回与 sessions、各自决策 turn 对齐的 advantage。"""
    center, scale = normalized([session["reward"] for session in sessions], std_floor)
    trajectory = [(session["reward"] - center) / scale for session in sessions]
    returns = [
        turn_returns(session["progress_history"], session["task_success"], progress_weight)
        for session in sessions
    ]
    pooled = [value for values in returns for value in values]
    if not pooled or turn_weight == 0:
        return [[value] * len(values) for value, values in zip(trajectory, returns, strict=True)]
    turn_center, turn_scale = normalized(pooled, std_floor)
    return [
        [traj + turn_weight * (value - turn_center) / turn_scale for value in values]
        for traj, values in zip(trajectory, returns, strict=True)
    ]
