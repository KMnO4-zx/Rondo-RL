"""session 的请求记录 → 训练序列；reward → 同一个任务的组内 advantage → Datum。

一条训练序列 = 第 1 轮 prompt + Σ（采样得到的 response token + 模板渲染出的间隔）。
response 的位置有 logprobs 和 advantage；间隔（工具结果、下一轮的生成提示）只做上下文。
图片按 expected_tokens 展开，强制补入的思考闭合符、compaction 摘要与图片、工具结果一样不携带训练信号。
"""

from dataclasses import dataclass

import pytrio as trio

from pytrio_shim import multimodal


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


def sequence(chain: list[dict], advantage: float) -> trio.Datum:
    """一条链 → 一个训练样本。序列右移一格做 target，所以 response 的 logprobs / advantage 也右移一格。"""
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
        logprobs += [lp if train else 0.0 for lp, train in zip(r["logprobs"], mask, strict=True)]
        advantages += [advantage if train else 0.0 for train in mask]
        tokens += r["response_tokens"]
        layout += [None] * len(r["response_tokens"])
    targets, logprobs, advantages = expand_images(tokens, layout, logprobs, advantages)
    datum = trio.Datum(
        model_input=multimodal.model_input(tokens[:-1], layout[:-1]),
        loss_fn_inputs={"target_tokens": targets, "logprobs": logprobs, "advantages": advantages},
    )
    assert len(datum.model_input) == len(targets) == len(logprobs) == len(advantages)
    return datum


def build_segments(sessions: list[dict], vocab: int) -> tuple[list[TrajectorySegment], dict]:
    """一步的所有 session → (带原轨迹归属的训练链, 指标)。advantage = reward − 同组 reward 的均值；整组 reward 相同的没有梯度，跳过。

    vocab 是 len(tokenizer)。采样器偶尔会采到词表以外的 token id（模型的输出层比 tokenizer 的词表长，多出来的位置从没用过；
    73 步训练里遇到过一次）。这种 id 没有文字，harness 看不到它，可 render_prompt 回放采样时的 token，它就留在这个
    session 之后每一轮的 prompt 里。PyTRIO 的客户端见到词表以外的 id 会拒收整个 batch：带着它的链不训练。
    """
    groups: dict[str, list[float]] = {}
    for s in sessions:
        groups.setdefault(s["task"], []).append(s["reward"])
    mean_reward = {task: sum(rewards) / len(rewards) for task, rewards in groups.items()}

    data, metrics = [], {"trajectory/chains": 0, "trajectory/breaks": 0, "trajectory/outside_vocab": 0, "trajectory/trainable_tokens": 0}
    for session_index, s in enumerate(sessions):
        split = chains(s["requests"])
        metrics["trajectory/chains"] += len(split)
        metrics["trajectory/breaks"] += max(len(split) - 1, 0)
        advantage = s["reward"] - mean_reward[s["task"]]
        if advantage:
            # 只查 response 就够：链里的 prompt 要么是 tokenizer 编出来的，要么是前面的 prompt + response 原样回放
            kept = [chain for chain in split if all(t < vocab for r in chain for t in r["response_tokens"])]
            metrics["trajectory/outside_vocab"] += len(split) - len(kept)
            data += [
                TrajectorySegment(
                    trajectory_id=s.get("sid", f"session-{session_index}"),
                    context_segment_id=segment_id(chain[0]),
                    chain_index=chain_index,
                    datum=sequence(chain, advantage),
                )
                for chain_index, chain in enumerate(kept)
            ]
            metrics["trajectory/trainable_tokens"] += sum(
                sum(train_mask(r)) for chain in kept for r in chain
            )
    turns = [len(s["requests"]) for s in sessions]
    links = sum(turns) - sum(t > 0 for t in turns)  # 相邻两次请求之间的衔接处
    return data, metrics | {
        "trajectory/requests_per_session": sum(turns) / len(turns),
        # 接续率：上一轮的 prompt + response 原样留在下一轮 prompt 里的比例（harness 改写历史、压缩上下文会断链）
        "trajectory/continuation_rate": 1 - metrics["trajectory/breaks"] / max(1, links),
    }


def build(sessions: list[dict], vocab: int) -> tuple[list[trio.Datum], dict]:
    """保留原有 Datum 列表接口；需要跨 compact 聚合时使用 build_segments。"""
    segments, metrics = build_segments(sessions, vocab)
    return [segment.datum for segment in segments], metrics
