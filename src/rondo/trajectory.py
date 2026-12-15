"""session 的请求记录 → 训练序列；reward → 同一个任务的组内 advantage → Datum。

一条训练序列 = 第 1 轮 prompt + Σ（采样得到的 response token + 模板渲染出的间隔）。
response 的位置有 logprobs 和 advantage；间隔（工具结果、下一轮的生成提示）只做上下文。
图片按 expected_tokens 展开，强制补入的思考闭合符、compaction 摘要与图片、工具结果一样不携带训练信号。
"""

from dataclasses import dataclass

import pytrio as trio

from pytrio_shim import multimodal
from rondo import neso


@dataclass(frozen=True)
class TrajectorySegment:
    """一条原始轨迹中的一条训练链；PyTRIO 只接收其中的 datum。"""

    trajectory_id: str
    context_segment_id: int
    chain_index: int
    datum: trio.Datum


def segment_id(request: dict) -> int:
    return request.get("context_segment_id", 0)


def train_mask(request: dict) -> list[bool]:
    if request.get("is_compaction", False):
        return [False] * len(request["response_tokens"])
    return request.get("response_train_mask", [True] * len(request["response_tokens"]))


def prompt_layout(request: dict) -> list:
    return request.get("prompt_layout", [None] * len(request["prompt_tokens"]))


def layout_key(layout: list) -> list:
    return [
        (image.digest, image.expected_tokens) if image is not None else None
        for image in layout
    ]


def linked(prev: dict, cur: dict) -> bool:
    """上一轮的 prompt + response 是这一轮 prompt 的严格前缀，历史图片也完全一致。"""
    joined = prev["prompt_tokens"] + prev["response_tokens"]
    if cur["prompt_tokens"][: len(joined)] != joined:
        return False
    if "prompt_layout" not in prev and "prompt_layout" not in cur:
        return True
    previous_layout = prompt_layout(prev) + [None] * len(prev["response_tokens"])
    return layout_key(previous_layout) == layout_key(prompt_layout(cur)[: len(joined)])


def chains(requests: list[dict]) -> list[list[dict]]:
    """把一个 session 的请求串成链：compact 分段或 token 前缀接不上时另起一条。"""
    groups = []
    for r in requests:
        previous = groups[-1][-1] if groups else None
        if previous is None or segment_id(previous) != segment_id(r) or not linked(previous, r):
            groups.append([])
        groups[-1].append(r)
    return groups


def expand_images(tokens, layout, logprobs, advantages):
    if not any(image is not None for image in layout):
        return tokens[1:], logprobs, advantages
    targets, expanded_logprobs, expanded_advantages = [], [], []
    for index in range(len(tokens) - 1):
        image = layout[index]
        target = tokens[index + 1] if layout[index + 1] is None else 0
        trainable = bool(logprobs[index] or advantages[index])
        if image is None:
            targets.append(target)
            expanded_logprobs.append(logprobs[index])
            expanded_advantages.append(advantages[index])
            continue
        targets += [0] * (image.expected_tokens - 1)
        targets.append(target if trainable else 0)
        expanded_logprobs += [0.0] * (image.expected_tokens - 1)
        expanded_logprobs.append(logprobs[index])
        expanded_advantages += [0.0] * (image.expected_tokens - 1)
        expanded_advantages.append(advantages[index])
    return targets, expanded_logprobs, expanded_advantages


def sequence(chain: list[dict], advantage: float | dict[int, float]) -> trio.Datum:
    """一条链 → 一个训练样本；Neso 可用 decision_turn_id → advantage 的映射。"""
    tokens = list(chain[0]["prompt_tokens"])
    layout = list(prompt_layout(chain[0]))
    logprobs, advantages = [], []  # 图片展开前，和 target_tokens（= tokens[1:]）逐位对齐
    for r in chain:
        gap = len(tokens)
        tokens += r["prompt_tokens"][gap:]  # 间隔
        layout += prompt_layout(r)[gap:]
        logprobs += [0.0] * (len(tokens) - 1 - len(logprobs))
        advantages += [0.0] * (len(tokens) - 1 - len(advantages))
        mask = train_mask(r)
        if isinstance(advantage, dict) and not r.get("is_compaction", False):
            assert r["decision_turn_id"] in advantage
        turn_advantage = (
            0.0 if r.get("is_compaction", False) else advantage[r["decision_turn_id"]]
        ) if isinstance(advantage, dict) else advantage
        logprobs += [lp if train else 0.0 for lp, train in zip(r["logprobs"], mask, strict=True)]
        advantages += [turn_advantage if train else 0.0 for train in mask]
        tokens += r["response_tokens"]
        layout += [None] * len(r["response_tokens"])
    targets, logprobs, advantages = expand_images(tokens, layout, logprobs, advantages)
    datum = trio.Datum(
        model_input=multimodal.model_input(tokens[:-1], layout[:-1]),
        loss_fn_inputs={"target_tokens": targets, "logprobs": logprobs, "advantages": advantages},
    )
    assert len(datum.model_input) == len(targets) == len(logprobs) == len(advantages)
    return datum


def build_segments(
    sessions: list[dict], vocab: int, *, turn_advantage_weight: float = 0.0,
    advantage_std_floor: float = 0.01, progress_weight: float = 0.5,
) -> tuple[list[TrajectorySegment], dict]:
    """一步的所有 session → 带原轨迹归属的训练链；Neso 额外使用 pooled turn advantage。"""
    robot_mode = "progress_history" in sessions[0]
    assert all(("progress_history" in session) == robot_mode for session in sessions)
    # 服务失效等基础设施失败产生的空轨迹不参与组内基线和训练。
    training_sessions = [session for session in sessions if session["requests"]] if robot_mode else sessions
    groups: dict[str, list[dict]] = {}
    for session in training_sessions:
        groups.setdefault(session["task"], []).append(session)
    advantages: dict[int, float | dict[int, float]] = {}
    for group in groups.values():
        if robot_mode:
            calculated = neso.group_advantages(
                group, turn_advantage_weight, advantage_std_floor, progress_weight
            )
            for session, values in zip(group, calculated, strict=True):
                assert len(values) == session["decision_turns"]
                advantages[id(session)] = dict(enumerate(values, 1))
        else:
            center = sum(session["reward"] for session in group) / len(group)
            for session in group:
                advantages[id(session)] = session["reward"] - center

    data, metrics = [], {"trajectory/chains": 0, "trajectory/breaks": 0, "trajectory/outside_vocab": 0, "trajectory/trainable_tokens": 0}
    for session_index, session in enumerate(training_sessions):
        split = chains(session["requests"])
        metrics["trajectory/chains"] += len(split)
        metrics["trajectory/breaks"] += max(len(split) - 1, 0)
        advantage = advantages[id(session)]
        has_signal = any(advantage.values()) if isinstance(advantage, dict) else bool(advantage)
        if has_signal:
            kept = [chain for chain in split if all(t < vocab for r in chain for t in r["response_tokens"])]
            metrics["trajectory/outside_vocab"] += len(split) - len(kept)
            data += [
                TrajectorySegment(
                    trajectory_id=session.get("sid", f"session-{session_index}"),
                    context_segment_id=segment_id(chain[0]),
                    chain_index=chain_index,
                    datum=sequence(chain, advantage),
                )
                for chain_index, chain in enumerate(kept)
            ]
            metrics["trajectory/trainable_tokens"] += sum(
                sum(train_mask(r)) for chain in kept for r in chain
            )
    turns = [len(session["requests"]) for session in training_sessions]
    links = sum(turns) - sum(t > 0 for t in turns)
    return data, metrics | {
        "trajectory/requests_per_session": sum(turns) / len(turns) if turns else 0,
        "trajectory/continuation_rate": 1 - metrics["trajectory/breaks"] / max(1, links),
    }


def build(
    sessions: list[dict], vocab: int, *, turn_advantage_weight: float = 0.0,
    advantage_std_floor: float = 0.01, progress_weight: float = 0.5,
) -> tuple[list[trio.Datum], dict]:
    """保留原有 Datum 列表接口；需要跨 compact 聚合时使用 build_segments。"""
    segments, metrics = build_segments(
        sessions, vocab, turn_advantage_weight=turn_advantage_weight,
        advantage_std_floor=advantage_std_floor, progress_weight=progress_weight,
    )
    return [segment.datum for segment in segments], metrics


def optimization_segment_batches(segments: list[TrajectorySegment], size: int | None) -> list[list[TrajectorySegment]]:
    """按原轨迹切优化 batch；同一轨迹的 compact 片段永不拆到两次更新。"""
    if size is None:
        return [segments] if segments else []
    grouped: dict[str, list[TrajectorySegment]] = {}
    for segment in segments:
        grouped.setdefault(segment.trajectory_id, []).append(segment)
    trajectories = list(grouped.values())
    return [
        [segment for group in trajectories[start:start + size] for segment in group]
        for start in range(0, len(trajectories), size)
    ]


def optimization_batches(segments: list[TrajectorySegment], size: int | None) -> list[list[trio.Datum]]:
    """保留原有 Datum batch 接口。"""
    return [
        [segment.datum for segment in batch]
        for batch in optimization_segment_batches(segments, size)
    ]
