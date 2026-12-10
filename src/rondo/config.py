"""TrainConfig：一份 config.yaml 就是一次实验的全部参数。"""

import runpy
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_MODEL = "Qwen/Qwen3.5-4B:peft:256k"  # 合并前固定使用的模型；兼容没有 model 字段的旧 YAML


@dataclass
class TrainConfig:
    path: Path  # 这份 config.yaml
    model: str  # PyTRIO 的模型 ID；新训基座和独立 rollout 的默认模型
    harness: str  # rondo.harness.RECIPES 里的一个
    tasks: list[dict]  # 任务列表；reward 的定义在每个任务的 test 里
    steps: int
    tasks_per_step: int  # 每步抽几道题
    sessions_per_task: int  # 每道题几个 session，也就是 GRPO 的组大小
    concurrency: int  # 同时最多跑几个 session（PyTRIO 的在途请求上限也设成这个数，SDK 默认 16）
    max_turns: int  # 每个 session 最多请求模型这么多次，shim 执行
    max_tokens: int  # 每次回复最多生成多少 token
    temperature: float
    top_p: float
    timeout: int  # 一个 session 最多跑多少秒，超时杀掉
    eval_timeout: int  # 评分最多跑多少秒
    lr: float
    save_every: int  # 每隔多少 step 存一次档（最后一步一定存），0 表示只在最后一步存
    resume: str | None  # 上次的 runs/<时间> 目录：从这里接着训
    swanlab: dict  # 原样展开成 swanlab.init 的关键字参数
    thinking: bool = True  # Qwen chat template 是否开启思考；训练和评测共用
    reasoning_budget: int | None = None  # 思考 token 上限；必须小于 max_tokens，null 表示不主动闭合
    mcp: dict | None = None  # 可选远程 MCP：{名字: {url, headers}}；task["mcp"] 可覆盖
    init_from: str | None = None  # 从 Train checkpoint 加载权重，开始新的训练；不恢复优化器和步数
    lora_rank: int = 32  # 从基座新建 LoRA 时的 rank；从 checkpoint 初始化或续训时由 checkpoint 决定
    loss_fn: str = "importance_sampling"  # PyTRIO 内置策略损失函数
    loss_fn_config: dict | None = None  # 原样传给 PyTRIO；null 表示使用该 loss 的默认参数

    def __post_init__(self):
        if self.init_from and self.resume:
            raise ValueError("init_from and resume are mutually exclusive")


def load(path) -> TrainConfig:
    """读一份 config.yaml。tasks 指向例子目录里的一个 .py 文件，取它的 tasks 列表。"""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg.setdefault("model", DEFAULT_MODEL)
    cfg["path"] = path
    cfg["tasks"] = runpy.run_path(str(path.parent / cfg["tasks"]))["tasks"]
    return TrainConfig(**cfg)
