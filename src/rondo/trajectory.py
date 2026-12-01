"""session 的请求记录 → 训练序列；reward → 同一个任务的组内 advantage → Datum。

一条训练序列 = 第 1 轮 prompt + Σ（采样得到的 response token + 模板渲染出的间隔）。
response 的位置有 logprobs 和 advantage；间隔（工具结果、下一轮的生成提示）只做上下文。
"""

import pytrio as trio


def linked(prev: dict, cur: dict) -> bool:
    """上一轮的 prompt + response 是这一轮 prompt 的严格前缀。"""
    joined = prev["prompt_tokens"] + prev["response_tokens"]
    return cur["prompt_tokens"][: len(joined)] == joined


def chains(requests: list[dict]) -> list[list[dict]]:
    """把一个 session 的请求串成链：接得上的归一条，接不上的地方断开。"""
    groups = []
    for r in requests:
        if not groups or not linked(groups[-1][-1], r):
            groups.append([])
        groups[-1].append(r)
    return groups


def sequence(chain: list[dict], advantage: float) -> trio.Datum:
    """一条链 → 一个训练样本。序列右移一格做 target，所以 response 的 logprobs / advantage 也右移一格。"""
    tokens = list(chain[0]["prompt_tokens"])
    logprobs, advantages = [], []  # 和 target_tokens（= tokens[1:]）逐位对齐
    for r in chain:
        tokens += r["prompt_tokens"][len(tokens):]  # 间隔
        logprobs += [0.0] * (len(tokens) - 1 - len(logprobs))
        advantages += [0.0] * (len(tokens) - 1 - len(advantages))
        logprobs += r["logprobs"]
        advantages += [advantage] * len(r["logprobs"])
        tokens += r["response_tokens"]
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "logprobs": logprobs, "advantages": advantages},
    )


def build(sessions: list[dict], vocab: int) -> tuple[list[trio.Datum], dict]:
    """一步的所有 session → (训练样本, 指标)。advantage = reward − 同组 reward 的均值；整组 reward 相同的没有梯度，跳过。

    vocab 是 len(tokenizer)。采样器偶尔会采到词表以外的 token id（模型的输出层比 tokenizer 的词表长，多出来的位置从没用过；
    73 步训练里遇到过一次）。这种 id 没有文字，harness 看不到它，可 render_prompt 回放采样时的 token，它就留在这个
    session 之后每一轮的 prompt 里。PyTRIO 的客户端见到词表以外的 id 会拒收整个 batch：带着它的链不训练。
    """
    groups: dict[str, list[float]] = {}
    for s in sessions:
        groups.setdefault(s["task"], []).append(s["reward"])
    mean_reward = {task: sum(rewards) / len(rewards) for task, rewards in groups.items()}

    data, metrics = [], {"trajectory/chains": 0, "trajectory/breaks": 0, "trajectory/outside_vocab": 0, "trajectory/trainable_tokens": 0}
    for s in sessions:
        split = chains(s["requests"])
        metrics["trajectory/chains"] += len(split)
        metrics["trajectory/breaks"] += max(len(split) - 1, 0)
        advantage = s["reward"] - mean_reward[s["task"]]
        if advantage:
            # 只查 response 就够：链里的 prompt 要么是 tokenizer 编出来的，要么是前面的 prompt + response 原样回放
            kept = [chain for chain in split if all(t < vocab for r in chain for t in r["response_tokens"])]
            metrics["trajectory/outside_vocab"] += len(split) - len(kept)
            data += [sequence(chain, advantage) for chain in kept]
            metrics["trajectory/trainable_tokens"] += sum(len(r["response_tokens"]) for chain in kept for r in chain)
    turns = [len(s["requests"]) for s in sessions]
    links = sum(turns) - sum(t > 0 for t in turns)  # 相邻两次请求之间的衔接处
    return data, metrics | {
        "trajectory/requests_per_session": sum(turns) / len(turns),
        # 接续率：上一轮的 prompt + response 原样留在下一轮 prompt 里的比例（harness 改写历史、压缩上下文会断链）
        "trajectory/continuation_rate": 1 - metrics["trajectory/breaks"] / max(1, links),
    }
