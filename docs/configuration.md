# config.yaml 参数说明

以下列出全部 YAML 字段，值取自 SWE-Gym 示例。复制[示例配置](../examples/swegym_grpo/config.yaml)后按需修改；路径相对 YAML 所在目录。

```yaml
# 模型与任务
model: Qwen/Qwen3.5-4B:peft:256k # 必填：PyTRIO 模型 ID；新训基座、独立 rollout 的默认模型
harness: codex                   # codex / claude_code / kimi_code / pi / opencode / dsh
tasks: tasks_240.py              # Python 文件，暴露 tasks 列表；任务格式见示例

steps: 60                        # 训练步数
tasks_per_step: 4                # 每步任务组数
sessions_per_task: 16            # 每组独立轨迹数，即 GRPO 的 K
concurrency: 32                  # 本地 session 与 PyTRIO 在途请求的上限

# 每个 session 的生成与执行
max_turns: 50                    # 最多模型请求次数，不是机器人动作数
max_tokens: 8192                 # 单次回复的总 token 上限：思考、正文、工具调用共用
thinking: true                   # 是否启用 Qwen thinking；默认 true，训练与评测共用
reasoning_budget: null           # 思考 token 上限；默认 null 表示不主动闭合
temperature: 1.0                 # 采样温度
top_p: 1.0                       # nucleus sampling 概率阈值
timeout: 2400                    # 单 session 秒数；超时不评分，reward 为 0
eval_timeout: 1200               # 单 session 评分秒数
mcp: null                        # 可选远程 MCP，格式见下文；task["mcp"] 可覆盖

# 更新、存档与记录
lr: 4.0e-5                       # Adam 学习率；LoRA rank 固定为 32
save_every: 6                    # 每隔多少步保存；0 表示只在最后保存，最后一步总会保存
resume: null                     # 上次 runs/<时间> 目录；从最新 state 恢复模型和优化器
swanlab:                         # 原样传给 swanlab.init
  project: rondo-rl
  name: swegym-grpo
  mode: online                   # online / offline / disabled
```

`path` 是加载器自动记录的配置文件绝对路径，不需要写在 YAML 中。缺少无默认值字段或传入未知字段会直接报错。

## 模型与训练入口

- `rondo.train` 只读取 YAML 的 `model`；`rondo.rollout --model` 只覆盖当次独立 rollout，**不会改变训练基座**。独立 rollout 不带 `--model` 时与 YAML 一致，`--checkpoint` 用于加载训练后的采样权重。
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

## 图文轨迹约束

六个 harness 都支持原生图片读取。Responses、Chat Completions、Anthropic Messages 使用内联 Base64 PNG/JPEG/GIF/WebP，远程图片 URL 不会被抓取。图片、工具结果和强制闭合符没有 advantage；本地与远端 prompt token 数不一致时停止训练。历史图片或文本被改写时会断链，不会拼入原训练轨迹。
