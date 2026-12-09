"""单独运行 shim：python -m pytrio_shim [端口]。

用 PyTRIO 上的基座模型采样，不训练，也不挑 session：把手头任何一个能自定义 API 地址的
agent 指到 http://<本机>:9000 就能试。想看每次请求的 prompt 和回复，就在这里加打印。
"""

import argparse

import pytrio as trio
import uvicorn

from pytrio_shim.shim import Shim, create_app

MODEL = "Qwen/Qwen3.5-4B:peft:256k"


def show(record: dict) -> None:
    print(
        f"\n[{record['api']}] 第 {record['turn']} 次请求：prompt {record['prompt_length']} token，"
        f"回复 {len(record['response_tokens'])} token，{len(record['tool_calls'])} 个工具调用，"
        f"{record['seconds']} 秒\n{record['text']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, default=9000)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-budget", type=int)
    args = parser.parse_args()
    trio.configure()
    sampler = trio.ServiceClient().create_sampling_client(args.model)
    shim = Shim(
        sampler,
        sampler.get_tokenizer(),
        model=args.model,
        max_tokens=args.max_tokens,
        reasoning_budget=args.reasoning_budget,
        guest=True,
        on_request=show,
    )
    uvicorn.run(create_app(shim), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
