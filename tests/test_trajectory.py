"""trajectory.py：找链 → 序列与对齐 → reward 变成组内 advantage；产出的 Datum 过一遍 SDK 自己的校验。"""

import pytest

from rondo import trajectory


def request(prompt, response, logprob=-1.0):
    return {"prompt_tokens": prompt, "response_tokens": response, "logprobs": [logprob] * len(response)}


def values(datum, key):
    return datum.loss_fn_inputs[key].data


def test_chains_follow_the_token_prefix():
    a, b = request([1, 2], [3, 4]), request([1, 2, 3, 4, 5, 6], [7])  # b 的 prompt 接在 a 的后面
    c = request([9, 10], [11])  # 接不上：harness 改写了历史
    assert trajectory.chains([a, b, c]) == [[a, b], [c]]
    assert trajectory.chains([a, c]) == [[a], [c]]
    assert trajectory.chains([]) == []


def test_sequence_is_shifted_and_only_responses_carry_signal():
    # 序列：prompt 1 2 | response 3 4 | 间隔 5 6 | response 7
    datum = trajectory.sequence([request([1, 2], [3, 4], -0.25), request([1, 2, 3, 4, 5, 6], [7], -0.5)], 0.75)
    tokens = [1, 2, 3, 4, 5, 6, 7]
    assert datum.model_input.to_ints() == tokens[:-1]
    assert values(datum, "target_tokens") == tokens[1:]
    # target_tokens[i] 由 model_input[i] 预测：response 的 logprob 落在它前一个位置上，间隔是 0
    assert values(datum, "logprobs") == [0.0, -0.25, -0.25, 0.0, 0.0, -0.5]
    assert values(datum, "advantages") == [0.0, 0.75, 0.75, 0.0, 0.0, 0.75]


def test_build_subtracts_the_group_mean_and_skips_flat_groups():
    sessions = [
        {"task": "t1", "reward": 1.0, "requests": [request([1], [2, 3]), request([1, 2, 3, 9], [4])]},
        {"task": "t1", "reward": 0.0, "requests": [request([5], [6])]},
        {"task": "t2", "reward": 0.0, "requests": [request([7], [8])]},  # 整组 reward 相同，没有梯度
        {"task": "t2", "reward": 0.0, "requests": []},
    ]
    data, metrics = trajectory.build(sessions, vocab=100)
    assert len(data) == 2
    assert [values(d, "advantages") for d in data] == [[0.5, 0.5, 0.0, 0.5], [-0.5]]
    assert metrics == {
        "trajectory/chains": 3,
        "trajectory/breaks": 0,
        "trajectory/outside_vocab": 0,
        "trajectory/trainable_tokens": 4,  # 2 + 1 + 1：只有带 advantage 的 session 算
        "trajectory/requests_per_session": 1.0,
        "trajectory/continuation_rate": 1.0,
    }


def test_metrics_count_breaks():
    broken = {"task": "a", "reward": 1.0, "requests": [request([1], [2]), request([1, 3], [4]), request([1, 3, 4, 5], [6])]}
    whole = {"task": "b", "reward": 1.0, "requests": [request([7], [8])]}
    partners = [{"task": "a", "reward": 0.0, "requests": []}, {"task": "b", "reward": 0.0, "requests": []}]
    data, metrics = trajectory.build([broken, whole, *partners], vocab=100)
    assert len(data) == 3  # 断成 2 条的那条轨迹 + 没断的那条
    assert metrics["trajectory/chains"] == 3
    assert metrics["trajectory/breaks"] == 1
    assert metrics["trajectory/continuation_rate"] == 0.5  # 2 处衔接断 1 处；没发过请求的 session 不算衔接
    assert metrics["trajectory/requests_per_session"] == 1.0


def test_build_skips_chains_that_hold_a_token_outside_the_vocabulary(tokenizer):
    """2026-11-30 的第 68 步撞上的：采样器采到 248319，len(tokenizer) 是 248077，PyTRIO 的客户端拒收了整个 batch。
    这种 token 没有文字，但回放时留在后面每一轮的 prompt 里，所以整个 session 的三轮接成一条链，整条链不训练。"""
    from pytrio.client.training_batch import plan_training_batch
    from pytrio.model.limits import TrainingLimits

    outside = len(tokenizer)
    hit = {
        "task": "t",
        "reward": 1.0,
        "requests": [request([1], [2]), request([1, 2], [3, outside]), request([1, 2, 3, outside, 5], [4])],
    }
    partner = {"task": "t", "reward": 0.0, "requests": [request([6], [7])]}
    data, metrics = trajectory.build([hit, partner], outside)
    assert (metrics["trajectory/chains"], metrics["trajectory/breaks"]) == (2, 0)
    assert metrics["trajectory/outside_vocab"] == 1
    assert metrics["trajectory/trainable_tokens"] == 1  # 只剩同组的另一个 session
    assert [d.model_input.to_ints() for d in data] == [[6]]
    assert [values(d, "advantages") for d in data] == [[-0.5]]
    plan_training_batch(  # SDK 的校验：过了
        data,
        loss_fn="importance_sampling",
        auto_shift=False,
        limits=TrainingLimits(max_batch_size=None, max_tokens_per_request=8, max_seq_len=None),
        tokenizer_vocab_size=len(tokenizer),
    )


def test_training_data_passes_the_sdks_validation_and_batching(tokenizer):
    """build 产出的 Datum 原样交给 SDK：forward_backward_async 发出去之前跑的就是这两个函数（校验，再切成物理微批）。
    这里用真的 token id（回复以 <|im_end|> 结尾）和真的 tokenizer 长度。"""
    from pytrio.client.builders.training import build_trainer_forward_payload
    from pytrio.client.training_batch import GradientAccumulationTotals, plan_training_batch
    from pytrio.model.limits import TrainingLimits

    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    sessions = [
        {"task": "t", "reward": 1.0, "requests": [request([1, 2], [3, 4, end]), request([1, 2, 3, 4, end, 5, 6], [7, end])]},
        {"task": "t", "reward": 0.0, "requests": [request([1, 2], [8, end])]},
    ]
    data, _ = trajectory.build(sessions, len(tokenizer))
    plan = plan_training_batch(
        data,
        loss_fn="importance_sampling",
        auto_shift=False,
        limits=TrainingLimits(max_batch_size=None, max_tokens_per_request=8, max_seq_len=None),  # 假的服务端上限
        tokenizer_vocab_size=len(tokenizer),  # SDK 用 len(tokenizer) 当 token id 的上界
    )

    assert [len(d.model_input) for d in data] == [8, 3]
    assert [(len(chunk.samples), chunk.input_tokens) for chunk in plan.chunks] == [(1, 8), (1, 3)]  # 两条放不进一次请求
    assert plan.totals == GradientAccumulationTotals(total_samples=2, total_active_tokens=11, total_advantage_tokens=7)

    payload = build_trainer_forward_payload(plan.chunks[0], None, False, plan.totals)
    assert (payload.loss.type, payload.auto_shift, len(payload.data)) == ("importance_sampling", False, 1)
    assert list(payload.data[0].target_ids) == values(data[0], "target_tokens")
    assert list(payload.data[0].logprobs) == [0.0, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0]
    assert list(payload.data[0].advantages) == [0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]



def test_robot_zero_request_sessions_do_not_pollute_advantages():
    high = {
        "sid": "high", "task": "t", "reward": 0.5, "decision_turns": 1,
        "requests": [request([1], [2]) | {"decision_turn_id": 1}],
        "progress_history": [0.0, 0.0], "peak_progress": 0.0, "task_success": False,
    }
    low = {
        "sid": "low", "task": "t", "reward": 0.0, "decision_turns": 1,
        "requests": [request([3], [4]) | {"decision_turn_id": 1}],
        "progress_history": [0.0, 0.0], "peak_progress": 0.0, "task_success": False,
    }
    invalid = {
        "sid": "invalid", "task": "t", "reward": 0.9, "decision_turns": 0,
        "requests": [], "progress_history": [0.3], "peak_progress": 0.3, "task_success": False,
    }

    segments, metrics = trajectory.build_segments([high, low, invalid], vocab=100)

    assert [segment.trajectory_id for segment in segments] == ["high", "low"]
    assert [values(segment.datum, "advantages") for segment in segments] == [
        pytest.approx([2**-0.5]), pytest.approx([-(2**-0.5)]),
    ]
    empty, empty_metrics = trajectory.build_segments([invalid], vocab=100)
    assert empty == [] and empty_metrics["trajectory/requests_per_session"] == 0


def test_compaction_segments_keep_their_trajectory_and_mask_the_summary():
    first = request([1, 2], [3, 4]) | {"context_segment_id": 0, "decision_turn_id": 1}
    compact = request([1, 2, 3, 4, 9], [5, 6]) | {
        "context_segment_id": 0, "is_compaction": True, "decision_turn_id": None,
    }
    following = request([20, 21], [22]) | {"context_segment_id": 1, "decision_turn_id": 2}
    assert trajectory.chains([first, compact, following]) == [[first, compact], [following]]

    datum = trajectory.sequence([first, compact], 0.5)
    assert values(datum, "logprobs") == [0.0, -1.0, -1.0, 0.0, 0.0, 0.0]
    assert values(datum, "advantages") == [0.0, 0.5, 0.5, 0.0, 0.0, 0.0]

    sessions = [
        {"sid": "robot-0", "task": "t", "reward": 1.0, "requests": [first, compact, following]},
        {"task": "t", "reward": 0.0, "requests": []},
    ]
    segments, metrics = trajectory.build_segments(sessions, vocab=100)
    assert [(s.trajectory_id, s.context_segment_id, s.chain_index) for s in segments] == [
        ("robot-0", 0, 0), ("robot-0", 1, 1),
    ]
    assert metrics["trajectory/trainable_tokens"] == 3
    data, _ = trajectory.build(sessions, vocab=100)
    assert data == [segment.datum for segment in segments]
