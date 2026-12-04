"""用 SWE-Gym 的成功轨迹做异步 LoRA SFT。运行：uv run python scripts/swegym_sft.py"""

import asyncio
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

MODEL = "Qwen/Qwen3.5-4B:peft:256k"
DATASET = Path(__file__).resolve().parents[1] / "datasets" / "train.jsonl"
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
LORA_RANK = 32
SEED = 42


def build_datum(row, tokenizer):
    tokens = tokenizer.apply_chat_template(
        row["messages"], tools=row["tools"], enable_thinking=True,
        add_generation_prompt=False, tokenize=True, return_dict=False,
    )
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    empty_think = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    open_think = tokenizer.encode("<think>\n", add_special_tokens=False)
    end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    starts = [
        i + len(header)
        for i, token in enumerate(tokens)
        if token == header[0] and tokens[i:i + len(header)] == header
    ]
    assert len(starts) == sum(m["role"] == "assistant" for m in row["messages"])
    weights = np.zeros(len(tokens), dtype=np.float32)
    for start in starts:
        # 旧轨迹跳过整个空思考块；有真实思考时只跳过模板预填的开标签。
        for prefix in (empty_think, open_think):
            if tokens[start:start + len(prefix)] == prefix:
                start += len(prefix)
                break
        end = tokens.index(end_token, start)
        weights[start:end + 1] = 1  # 回复原文（含工具调用）和结束符
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]},
    )


async def log_step(progress, step, forward, update, supervised_tokens, avg_context_length):
    result = await forward
    await update
    loss = result.metrics["loss_sum"] / supervised_tokens
    swanlab.log(
        {"loss": loss, "supervised_tokens": supervised_tokens, "avg_context_length": avg_context_length},
        step=step,
    )
    progress.set_postfix(loss=f"{loss:.4f}", supervised_tokens=supervised_tokens, refresh=False)
    progress.update(1)
    tqdm.write(f"step {step}/{progress.total}  loss={loss:.4f}  avg_context_length={avg_context_length:.2f} tokens")


async def main():
    with DATASET.open() as f:
        rows = [json.loads(line) for line in f]
    random.Random(SEED).shuffle(rows)
    client = await trio.ServiceClient().create_lora_training_client_async(
        base_model=MODEL, rank=LORA_RANK, seed=SEED,
    )
    tokenizer = client.get_tokenizer()
    adam = trio.AdamParams(learning_rate=LEARNING_RATE)
    swanlab.init(project="rondo-rl", name="swegym-sft", config={
        "model": MODEL, "epochs": 1, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "lora_rank": LORA_RANK, "seed": SEED, "samples": len(rows),
    })

    # 按训练顺序提交 forward/backward 和参数更新，最多两批在途，按步序回收结果。
    pending = deque()
    batches = range(0, len(rows), BATCH_SIZE)
    with tqdm(
        total=len(batches), desc="SFT", unit="step", dynamic_ncols=True, smoothing=0, miniters=1,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [已用 {elapsed}，剩余 {remaining}{postfix}]",
    ) as progress:
        for step, start in enumerate(batches, 1):
            batch = [build_datum(row, tokenizer) for row in rows[start:start + BATCH_SIZE]]
            supervised = sum(int(d.loss_fn_inputs["weights"].to_numpy().sum()) for d in batch)
            avg_length = sum(d.model_input.length for d in batch) / len(batch)
            forward = await client.forward_backward_async(batch, loss_fn="cross_entropy")
            update = await client.optim_step_async(adam)
            pending.append((step, forward, update, supervised, avg_length))
            if len(pending) == 2:
                await log_step(progress, *pending.popleft())
        for submitted in pending:
            await log_step(progress, *submitted)

    state = await (await client.save_state_async("swegym-sft"))
    weights = await (await client.save_weights_for_sampler_async("swegym-sft"))
    print(f"训练 checkpoint: {state.path}\n采样权重: {weights.path}")
    swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
