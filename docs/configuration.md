# config.yaml 参数说明

以下列出全部 YAML 字段。通用示例见 [SWE-Gym](../examples/swegym_grpo/config.yaml)，Neso 专用字段见 [三阶段配置](../examples/neso/README.md)；路径相对 YAML 所在目录。未写入 YAML 的可选字段使用这里列出的默认值。

```yaml
# 模型与任务
model: Qwen/Qwen3.5-4B:peft:256k # PyTRIO 模型 ID；新训基座、独立 rollout 的默认模型
display_name: null                # PyTRIO 工作区中的训练任务名称
description: null                 # PyTRIO 训练任务说明
harness: codex                   # codex / claude_code / kimi_code / pi / opencode / dsh
tasks: tasks_240.py              # Python 文件，暴露 tasks 列表；任务格式见示例

steps: 60                        # 训练步数
tasks_per_step: 4                # 每步任务组数
sessions_per_task: 16            # 每组独立轨迹数，即 GRPO 的 K
concurrency: 32                  # 本地 session 与 PyTRIO 在途请求的上限

# 每个 session 的生成与执行
max_turns: 50                    # 最多模型请求次数（含 compaction），不是机器人决策数
max_tokens: 8192                 # 单次回复的总 token 上限：思考、正文、工具调用共用
context_window: null             # Codex 上下文预算；null 表示沿用 harness 默认值
compact_token_limit: null        # 自动 compaction 触发阈值；设置时也需要 context_window
max_compactions: null            # 每 session 允许的摘要次数；0 禁止，null 不限制
thinking: true                   # 是否启用 Qwen thinking；默认 true，训练与评测共用
reasoning_budget: null           # 思考 token 上限；默认 null 表示不主动闭合
reasoning_effort: null           # 可选 Qwen reasoning effort；写入 Codex 并传给 chat template
temperature: 1.0                 # 采样温度
top_p: 1.0                       # nucleus sampling 概率阈值
top_k: -1                        # top-k；-1 禁用
stop_token_ids: null             # 除内置 248046 外额外的 stop token id 列表
timeout: 2400                    # 单 session 秒数；普通任务超时 reward 为 0，Neso 保留进度奖励
eval_timeout: 1200               # 单 session 评分秒数
mcp: null                        # 可选远程 MCP，格式见下文；task["mcp"] 可覆盖

# 更新、存档与记录
lora_rank: 32                    # 从基座新建 LoRA 时的 rank；checkpoint 初始化或续训由 checkpoint 决定
loss_fn: importance_sampling     # importance_sampling / ppo / cispo / dro
loss_fn_config: null             # 所选 loss 的 PyTRIO 参数；null 表示默认
lr: 4.0e-5                       # Adam 学习率
adam_beta1: 0.9
adam_beta2: 0.95                 # PyTRIO 默认值；Neso 改为 0.98
adam_weight_decay: 0.0
optimization_batch_size: null    # 每次 optimizer step 的原始轨迹数；null 表示一步一次更新
step_offset: 0                   # 只加到 SwanLab step，不影响本地 checkpoint 编号
save_every: 6                    # 每隔多少步保存；0 表示只在最后保存，最后一步总会保存
init_from: null                  # 可选 Train checkpoint URI：加载权重开始新训练，不恢复优化器
resume: null                     # 上次 runs/<时间> 目录；从最新 state 恢复模型和优化器，与 init_from 互斥
curriculum: null                 # Neso 课程树参数；null 使用原 epoch 洗牌
curriculum_from: null            # 新阶段继承课程的运行目录或 curriculum.json；与 resume 互斥
neso: null                       # Neso worker：source、simulator_python、startup/tool timeout
turn_advantage_weight: 0.0       # Neso turn advantage 的 λ；旧任务保持 0
trajectory_progress: final       # Neso 轨迹奖励使用 final / peak progress
progress_stagnation_limit: null  # 连续多少决策轮无新峰值后终止；null 关闭
progress_weight: 0.5
efficiency_weight: 0.05
efficiency_turn_budget: 64
advantage_std_floor: 0.01
swanlab:                         # 原样传给 swanlab.init
  project: rondo-rl
  name: swegym-grpo
  mode: online                   # online / offline / disabled
```

`path` 是加载器自动记录的配置文件绝对路径，不需要写在 YAML 中。缺少无默认值字段或传入未知字段会直接报错。

## 模型与训练入口

- `rondo.train` 只读取 YAML 的 `model`；`rondo.rollout --model` 只覆盖当次独立 rollout，**不会改变训练基座**。独立 rollout 不带 `--model` 时与 YAML 一致，`--checkpoint` 用于加载训练后的采样权重。
- 为兼容模型配置功能加入前的旧 YAML，缺少 `model` 时回退到 `Qwen/Qwen3.5-4B:peft:256k`。新配置和其他基座的续训配置都应显式填写 `model`。
- harness 中的模型名统一显示为 `Rondo-Model`，它只是请求标签；PyTRIO 实际采样和训练仍使用 YAML 的 `model`。启动时打印的 `PyTRIO base model` 才是实际基座。
- `display_name` 和 `description` 是 PyTRIO 工作区中的训练任务元数据，在新训、`init_from` 和 `resume` 时都会传给创建 trainer 的方法。默认 `null`，不影响旧配置；它们与 SwanLab 的 `swanlab.name` 相互独立。
- 新训和续训都会打印 PyTRIO 返回的 `trainer.model_id`，并断言它与 `model` 一致；每步 rollout 前还检查 trainer 与 sampler 的 `model_id` 一致。续训时 `model` 必须与检查点的基座相同。
- 开跑前用 `uv run trio model list --name <模型名>` 查询准确 ID、上下文长度及训练/采样可用性。harness 配置中的模型名只是本地标签，不决定实际模型。

例如，使用 27B 模型并将思考预算设为 8K：

```yaml
model: Qwen/Qwen3.8-27B
max_tokens: 16384
thinking: true
reasoning_budget: 8192
```

`Qwen/Qwen3.8-27B` 不带 `:peft:256k` 后缀，以模型目录返回的 ID 为准。启用预算时必须 `thinking: true` 且 `0 < reasoning_budget < max_tokens`。达到预算时 shim 补入 `</think>`，再用剩余 token 额度生成正文；自然生成的闭合符保留原 logprob，强制补入的闭合符不参与训练。因此启用预算后，harness 的一次回复内部可能有两次采样。

### Codex 上下文与 compaction

`context_window` 对应 Codex 顶层的 `model_context_window`，shim 也用它限制每次采样的 prompt 与输出总长度：思考结束后的第二次采样只使用实际剩余 token 额度，额度为 0 时不再请求 sampler。`compact_token_limit` 对应 `model_auto_compact_token_limit`，控制自动摘要的触发点；`max_tokens` 仍是单次回复上限。`compact_token_limit` 必须小于显式设置的 `context_window`。这些字段缺省均为 `null`：不会向 Codex 写入新的窗口或阈值，不在本地限制采样总长度，也不限制 compact 次数，旧 YAML 无需修改。无论是否配置次数上限，识别到的 compact 摘要都不参与训练。

Neso Stage 1 的上下文设置可以写成：

```yaml
context_window: 65536
compact_token_limit: 57344
max_compactions: 2
max_turns: 200  # 所有模型请求的安全上限，包含 compact 请求
max_tokens: 16384
reasoning_budget: 8192
```

`max_compactions` 由 shim 按 session 执行，不是 Codex 的原生字段。达到上限后，下一次 compact 请求直接返回 HTTP 400，不调用 sampler，session 记为 `compaction limit`；已有的环境改动仍照常评分。Stage 2/3 设置 `max_compactions: 0` 即不允许生成摘要。若保留 `compact_token_limit`，它只是上下文耗尽的触发边界，不会产生摘要：

```yaml
context_window: 65536
compact_token_limit: 57344
max_compactions: 0
```

shim 根据 Codex 的 `x-codex-turn-metadata` 识别 compact 请求，body 的 `client_metadata` 优先于 HTTP header。每次请求在内存记录和 `.trace.jsonl` 中带有：

- `turn`：从 1 开始的原始模型请求序号，包含 compact。
- `decision_turn_id`：只给正常决策请求编号；compact 为 `null`。
- `is_compaction`、`compaction_index`：是否为摘要及其序号。
- `context_segment_id`：初始为 0；摘要属于旧 segment，摘要后的请求进入新 segment。

`.result.json` 另记录 `decision_turns`、`compactions`、`context_segments` 和 `blocked_compactions`；`turns` 仍表示原始请求总数。SwanLab 对应增加 `rollout/decision_turns_mean`、`rollout/compactions`、`rollout/context_segments` 和 `rollout/blocked_compactions`。

compact 摘要的 `response_train_mask` 全为 `false`，其 old logprob 和 advantage 均为零；target 保留真实采样 token 以维持右移对齐，但不产生训练梯度。`trajectory.build_segments` 为每条训练链保留 `trajectory_id`、`context_segment_id` 和 `chain_index`，供后续按原始轨迹聚合跨 compact 的 loss；原有 `trajectory.build` 的返回值保持不变。

### 从训练好的权重开始新阶段

`init_from` 用于加载一个可访问的 Train checkpoint，**只继承模型权重**：训练从 step 0 开始，使用新的优化器状态、新的运行目录和新的 SwanLab 实验。它不会读取原实验的 `checkpoints.jsonl`，也不会恢复原训练步数。`model` 仍需填写 checkpoint 对应的实际基座 ID，加载后会检查两者是否一致。

```yaml
model: Qwen/Qwen3.5-4B:peft:256k
init_from: trio://run_jzqf7lk4ay5f/weights/rondo-step-000059-state
resume: null
```

`resume` 则用于 Rondo 断点续训，恢复模型、优化器、训练步数和原 SwanLab 实验。`init_from` 与 `resume` 同时设置会在配置加载时直接报错。

Neso 基础设施失败产生的 0-turn 轨迹不参与组内 advantage 或训练。

## 优化 batch 与阶段日志

- `optimization_batch_size` 按**原始轨迹**切分 optimizer step。一条轨迹 compact 后的多个训练 segment 始终进入同一 batch；`null` 保留原来“一次 rollout 后整体更新一次”的行为。Neso 设置为 128，使 512 条轨迹执行四次更新。
- `adam_beta1`、`adam_beta2`、`adam_weight_decay` 显式传给每次 `trio.AdamParams`。未配置时分别是 SDK 原默认值 `0.9 / 0.95 / 0.0`，旧 YAML 不变；Neso 使用 `0.9 / 0.98 / 0.0`。
- `step_offset` 只用于 `swanlab.log` 的全局 step，Stage 1/2/3 分别为 `0 / 30 / 50`。`checkpoints.jsonl`、存档名称和 `resume` 仍使用当前阶段的局部 step。
- `top_k`、`stop_token_ids` 直接加入 PyTRIO `SamplingParams`。shim 始终加入 `<|im_end|>`（248046），额外列表只写其他 id。`reasoning_effort` 同时写入 Codex `model_reasoning_effort` 和 Qwen `apply_chat_template`；不支持该参数的基座应保持 `null`。

## 监控与计算量台账

每个 session 都有独立 SwanLab 指标，key 以 `session/<sid>/` 开头；`sid` 内含 step，不会跨 step 覆盖：

- `reward`、`success`、`failed`、`decision_turns`；Neso 另有 `final_progress`、`peak_progress`、`stagnated`。
- `sampling_calls`、`sampling_input_tokens`、`sampling_output_tokens`、`sampling_seconds`。这些来自真实 PyTRIO 调用，reasoning budget 触发第二次采样时会分别计数。

每步汇总使用 `rollout/success_rate`、`rollout/reward_mean`、`rollout/sampling_*`。原始记录仍在各 step 的 `<sid>.result.json` 和 `<sid>.trace.jsonl` 中。

每个优化 batch 都有 SwanLab 指标 `batch/<index>/train/*`、`batch/<index>/opt/*`、本地数据量和 `seconds_forward_backward` / `seconds_optim_step`。全 step 的 `train/model_input_tokens`、`train/advantage_tokens`、`train/trajectories`、`train/skipped_trajectories` 统计实际送训数据；`train_total/loss_sum` 和 `train_total/token_count` 是各 batch 远端指标的**求和**，原来的 `train/*` 仍保持 batch 均值。

每个 step 另写 `step-XXXX/update.json`：

```json
{
  "step": 0,
  "loss_fn": "ppo",
  "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
  "batches": [{
    "batch": 0,
    "trajectory_ids": ["..."],
    "segments": [{"trajectory_id": "...", "context_segment_id": 0, "chain_index": 0}],
    "local": {"trajectories": 128, "segments": 128, "model_input_tokens": 0, "advantage_tokens": 0},
    "forward_backward_metrics": {"loss_mean": 0.0, "token_count": 0},
    "optim_metrics": {},
    "seconds": {"forward_backward": 0.0, "optim_step": 0.0}
  }]
}
```

`model_input_tokens` 包含图片展开后的 token，`advantage_tokens` 只计非零 advantage 位置。没有训练信号的轨迹不进入 batch，并单独计入 `train/skipped_trajectories`。完整 token/logprob 仍在 trace 中，`update.json` 的 trajectory/segment 归属用于对应实际进入 loss 的部分。

**H200 GPU-hours 不能由这些 token 数直接精确推出。** 这里的 seconds 是本地看到的远端调用墙钟时间，包含排队和网络，不等于 GPU 时间。若做近似估算，应分别校准采样和训练的有效吞吐，再使用 `GPU hours = FLOPs / (有效 FLOP/s × 3600)`；有效 FLOP/s 必须来自实际 GPU  profiling 或同配置基准，而不是直接套用 H200 峰值。逐 batch token、loss 和耗时已经提供校准所需台账，但不默认生成虚假的 H200 等效值。

## LoRA 与内置 loss

- `lora_rank` 只在未设置 `init_from` 或 `resume`、从基座新建 LoRA 时传给 `create_lora_training_client_async`，默认 32。从 checkpoint 初始化或续训时沿用 checkpoint 的 LoRA 配置，不会用该字段改写已有 rank。
- `loss_fn` 默认为 `importance_sampling`。当前 RL 轨迹包含 `target_tokens`、`logprobs` 和 `advantages`，可选择 PyTRIO 内置的 `importance_sampling`、`ppo`、`cispo` 或 `dro`。`cross_entropy` 是 SFT 损失，不适用于当前 RL 训练循环。
- `loss_fn_config` 是所选 loss 的参数字典，原样传给 `forward_backward_async`；`null` 表示使用 PyTRIO 默认参数。这里选择的是内置 loss，不是 `forward_backward_custom` 的 Python 自定义回调。

例如，使用 PPO 并将裁剪区间设为 `[0.8, 1.28]`：

```yaml
loss_fn: ppo
loss_fn_config:
  clip_low_threshold: 0.8
  clip_high_threshold: 1.28
```

`cispo` 也支持上述裁剪阈值，`dro` 支持 `beta`。参数语义和默认值以当前安装版本的 [PyTRIO loss 文档](https://docs.pytrio.com/guide/loss_fn) 为准。

## 任务与 MCP

`tasks` 文件的位置相对 YAML，文件暴露 `tasks` 列表；最小任务和完整任务生成方式分别见 [smoke](../examples/smoke/tasks.py) 与 [SWE-Gym](../examples/swegym_grpo/README.md)。

全局远程 MCP 示例：

```yaml
mcp:
  robot:
    url: http://host.docker.internal:18002/mcp
    headers:
      Authorization: Bearer REPLACE_WITH_SESSION_TOKEN
```

`headers` 可省略。任务字典里的 `task["mcp"]` 整体覆盖全局配置，可给每个 session 分配独立 endpoint/token，也可设为 `null` 禁用。真实 token 不要提交到仓库。

Codex、Claude Code、Kimi Code、OpenCode、dsh 使用各自原生 MCP 配置；目前只支持远程 MCP。pi 0.73.1 没有内置 MCP，给它配置 `mcp` 会断言失败。

## Neso 机器人任务与课程

完整构建、数据生成和三阶段命令见 [Neso 示例](../examples/neso/README.md)。机器人任务与普通文件修改任务不能混在同一配置中；机器人模式只支持 Codex，自动使用 `read-only` 并禁用 shell tool。Codex 0.172 将 MCP action tools 放在 Responses `namespace` 中；shim 以 `mcp__robot.init` 等完整名称展示给模型，并在回复中还原 `function_call.namespace`，不是只转发顶层 `function` 工具。

```yaml
neso:
  source: /opt/neso                    # 容器内固定版本 Neso 源码
  libero_source: /opt/LIBERO           # 容器内 LIBERO 源码；加入 worker PYTHONPATH
  simulator_python: /opt/neso/.venv/bin/python
  startup_timeout: 300
  tool_timeout: 300
curriculum:
  success_threshold: 0.25              # 组成功率严格大于它才达标，8 条即至少 3 条成功
  unlock_count: 2                     # 每个直接子节点至少两个不同初始状态达标后解锁父节点
  retire_count: 5                     # 非根节点五个不同状态达标后退休
  seed: 1234
curriculum_from: null                  # Stage 2/3 指向上阶段运行目录
turn_advantage_weight: 1.0
trajectory_progress: final
progress_stagnation_limit: 20
```

每条任务除 `id/instruction/image/repo/setup` 外使用：

```python
{
    "robot": {
        "environment": "libero",
        "init_kwargs": {"suite": "libero_spatial", "task": 0},
        "reset_kwargs": {"init_state": [...], "reference_state": [...], "gripper_target": 1.0},
        "objective": "place",
        "max_actions": 200,
    },
    "curriculum_node": "spatial-00/full",
    "curriculum_children": ["spatial-00/picking", "spatial-00/placing"],  # 非根节点省略
}
```

同一 `curriculum_node` 的所有初始状态必须声明一致的 children。`curriculum_from` 只用于新阶段；阶段内 `resume` 自动读取最近 checkpoint 对应 step 的 `step-XXXX/curriculum.json`，不会误用更晚的未完成状态。根节点解锁后永久 eligible 并有放回采样；非根节点优先选择未达标状态。

Neso 轨迹结果为 `z + 0.5p + 0.05e`，效率预算为 64 个决策轮。turn reward 使用 progress 差值和末轮成功奖励，计算无折扣 Monte Carlo return 后在同组所有 turn 上做 pooled 标准化；最终为轨迹 advantage 加 `turn_advantage_weight × turn advantage`，标准差下限由 `advantage_std_floor` 控制。Stage 3 将权重设为 0，并把 `trajectory_progress` 改为 `peak`。

每个 session 的 `.outcome.json` 保存 Neso 私有 outcome，`.result.json` 保存 `progress_history`、`peak_progress`、`task_success` 和 `stagnated`。progress 在下一决策前和轨迹结束时封存；compact 不算决策轮。停滞终止不会给成功奖励，但保留 progress 和已经产生的训练轨迹。

## 图文轨迹约束

六个 harness 都支持原生图片读取。Responses、Chat Completions、Anthropic Messages 使用内联 Base64 PNG/JPEG/GIF/WebP，远程图片 URL 不会被抓取。图片、工具结果和强制闭合符没有 advantage；本地与远端 prompt token 数不一致时停止训练。历史图片或文本被改写时会断链，不会拼入原训练轨迹。
