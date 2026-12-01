"""单独运行 shim：python -m pytrio_shim [端口]。

用 PyTRIO 上的基座模型采样，不训练，也不挑 session：把手头任何一个能自定义 API 地址的
agent 指到 http://<本机>:9000 就能试。想看每次请求的 prompt 和回复，就在这里加打印。
"""

import sys

import pytrio as trio
import uvicorn

from pytrio_shim.shim import Shim, create_app

MODEL = "Qwen/Qwen3.5-4B:peft:256k"


def show(record: dict) -> None:
    print(
        f"\n[{record['api']}] 第 {record['turn']} 次请求：prompt {len(record['prompt_tokens'])} token，"
        f"回复 {len(record['response_tokens'])} token，{len(record['tool_calls'])} 个工具调用，"
        f"{record['seconds']} 秒\n{record['text']}",
        flush=True,
    )


def main() -> None:
    trio.configure()
    sampler = trio.ServiceClient().create_sampling_client(MODEL)
    shim = Shim(sampler, sampler.get_tokenizer(), model=MODEL, guest=True, on_request=show)
    uvicorn.run(create_app(shim), host="0.0.0.0", port=int(sys.argv[1]) if len(sys.argv) > 1 else 9000)


if __name__ == "__main__":
    main()
