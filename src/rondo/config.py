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
    max_turns: int  # 每个 session 最多请求模型这么多次（含 compaction），shim 执行
    max_tokens: int  # 每次回复最多生成多少 token
    temperature: float
    top_p: float
    timeout: int  # 一个 session 最多跑多少秒，超时杀掉
    eval_timeout: int  # 评分最多跑多少秒
    lr: float
    save_every: int  # 每隔多少 step 存一次档（最后一步一定存），0 表示只在最后一步存
    resume: str | None  # 上次的 runs/<时间> 目录：从这里接着训
    swanlab: dict  # 原样展开成 swanlab.init 的关键字参数
    context_window: int | None = None  # Codex 的上下文预算；null 表示沿用 harness 默认值
    compact_token_limit: int | None = None  # 自动 compaction 的触发阈值；要求显式设置 context_window
    max_compactions: int | None = None  # 每个 session 允许的 compaction 次数；0 禁止，null 不限制
    thinking: bool = True  # Qwen chat template 是否开启思考；训练和评测共用
    reasoning_budget: int | None = None  # 思考 token 上限；必须小于 max_tokens，null 表示不主动闭合
    mcp: dict | None = None  # 可选远程 MCP：{名字: {url, headers}}；task["mcp"] 可覆盖
    init_from: str | None = None  # 从 Train checkpoint 加载权重，开始新的训练；不恢复优化器和步数
    lora_rank: int = 32  # 从基座新建 LoRA 时的 rank；从 checkpoint 初始化或续训时由 checkpoint 决定
    loss_fn: str = "importance_sampling"  # PyTRIO 内置策略损失函数
    loss_fn_config: dict | None = None  # 原样传给 PyTRIO；null 表示使用该 loss 的默认参数
    display_name: str | None = None  # PyTRIO 工作区中的训练任务名称
    description: str | None = None  # PyTRIO 训练任务说明
    top_k: int = -1  # PyTRIO top-k；-1 表示禁用
    stop_token_ids: list[int] | None = None  # 除 <|im_end|> 外额外停止的 token id
    reasoning_effort: str | None = None  # 传给 Codex 和 Qwen chat template
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_weight_decay: float = 0.0
    optimization_batch_size: int | None = None  # 每次 optimizer step 的轨迹数；null 保持一步一次更新
    step_offset: int = 0  # 只加到 SwanLab 的全局 step，不改变 checkpoint 局部步数
    curriculum: dict | None = None  # Neso 课程树参数；null 使用原来的 epoch 洗牌
    curriculum_from: str | None = None  # 上一阶段运行目录或 curriculum.json
    neso: dict | None = None  # 容器内 Neso worker 的 source、simulator_python、startup_timeout
    turn_advantage_weight: float = 0.0  # Neso 的 λ；0 保留旧任务的纯轨迹 advantage
    trajectory_progress: str = "final"  # Neso 轨迹 progress：final / peak
    progress_stagnation_limit: int | None = None  # 连续多少个决策轮没有严格刷新峰值就终止
    progress_weight: float = 0.5
    efficiency_weight: float = 0.05
    efficiency_turn_budget: int = 64
    advantage_std_floor: float = 0.01

    def __post_init__(self):
        if self.init_from and self.resume:
            raise ValueError("init_from and resume are mutually exclusive")
        if self.context_window is not None and (type(self.context_window) is not int or self.context_window <= 0):
            raise ValueError("context_window must be a positive integer")
        if self.compact_token_limit is not None:
            if type(self.compact_token_limit) is not int or self.compact_token_limit <= 0:
                raise ValueError("compact_token_limit must be a positive integer")
            if self.context_window is None:
                raise ValueError("compact_token_limit requires context_window")
            if self.compact_token_limit >= self.context_window:
                raise ValueError("compact_token_limit must be smaller than context_window")
        if self.max_compactions is not None and (type(self.max_compactions) is not int or self.max_compactions < 0):
            raise ValueError("max_compactions must be a nonnegative integer")
        if self.curriculum_from and self.resume:
            raise ValueError("curriculum_from is only for a new stage; resume restores its own curriculum")
        if self.curriculum_from and not self.curriculum:
            raise ValueError("curriculum_from requires curriculum")
        if self.trajectory_progress not in ("final", "peak"):
            raise ValueError("trajectory_progress must be final or peak")
        if self.optimization_batch_size is not None and (
            type(self.optimization_batch_size) is not int or self.optimization_batch_size <= 0
        ):
            raise ValueError("optimization_batch_size must be a positive integer")
        if self.progress_stagnation_limit is not None and (
            type(self.progress_stagnation_limit) is not int or self.progress_stagnation_limit <= 0
        ):
            raise ValueError("progress_stagnation_limit must be a positive integer")
        if type(self.step_offset) is not int or self.step_offset < 0:
            raise ValueError("step_offset must be a nonnegative integer")
        if type(self.top_k) is not int or self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 or a positive integer")
        if self.stop_token_ids is not None and any(type(token) is not int or token < 0 for token in self.stop_token_ids):
            raise ValueError("stop_token_ids must contain nonnegative integers")
        assert self.efficiency_turn_budget > 0
        assert 0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1
        assert self.adam_weight_decay >= 0 and self.advantage_std_floor > 0


def load(path) -> TrainConfig:
    """读一份 config.yaml。tasks 指向例子目录里的一个 .py 文件，取它的 tasks 列表。"""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg.setdefault("model", DEFAULT_MODEL)
    cfg["path"] = path
    cfg["tasks"] = runpy.run_path(str(path.parent / cfg["tasks"]))["tasks"]
    return TrainConfig(**cfg)
