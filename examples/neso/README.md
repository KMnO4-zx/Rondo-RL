# Neso Stage 1–3

用 Rondo-RL + PyTRIO 跑 Neso-27B 的前三个 RL 阶段。代码复用 Neso `d0c7587` 的 LIBERO backend、MCP worker 和物理 progress；训练池是**自建替代数据，不是作者未公开的原始 1,500 个状态**。

## 1. 构建镜像

LIBERO 固定为 `8f1084e3132a39270c3a13ebe37270a43ece2a01`：

```bash
docker build -f examples/neso/Dockerfile -t rondo/neso-libero:d0c7587 .
```

若当前 shell 没有继承 `docker` 组，用 `sg docker -c '<上述命令>'` 执行，不需要修改系统权限。

镜像包含 `/opt/neso`、独立 simulator Python 和 LIBERO。Codex 与 Rondo worker 由 rollout 挂载；模型不在容器里，仍通过宿主机 shim 调用 PyTRIO。镜像已在本仓库环境构建并通过 `pip check`，真实 worker 的 reset、MCP 动作和 main/wrist 双相机读取已验证。

## 2. 生成替代训练池

先生成 task 0 的 full/picking/placing 各 8 个状态，验证 reset、MCP、progress 和小步训练：

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/rondo" -w /rondo/examples/neso \
  rondo/neso-libero:d0c7587 \
  /opt/neso/.venv/bin/python generate_tasks.py \
  --neso-source /opt/neso --task-indices 0 --per-category 8 \
  --output tasks.jsonl
```

输出 `tasks.jsonl` 和 `tasks.manifest.json`；`tasks.eval-hashes.json` 缓存固定 LIBERO revision 的评测 hash，避免构造重试时重复计算。full/picking 从预设出发施加小幅物理扰动，placing 通过 Neso `EEFControl` 完成 rim 对准、双侧 grasp 和 lift；不使用 Neso-18K。每个任务包含显式 simulator state、reference state、gripper target、objective、课程节点和初始 progress；manifest 记录物理生成/reset 校验及与评测预设的 hash 排重。

完整池去掉 `--task-indices 0`，使用 `--per-category 500`，默认覆盖 10 个 Spatial 任务。生成器要求输出是不存在的新文件；先移走开发池产物，再生成完整池。小规模训练还需临时降低 `steps`、`tasks_per_step` 和 `optimization_batch_size`，但每组的 `sessions_per_task` 保持 8。

## 3. 依次训练三个阶段

```bash
uv run python -m rondo.train examples/neso/stage1/config.yaml
```

Stage 1 结束后，从运行目录的 `checkpoints.jsonl` 复制 step 29 的 `state` 完整 URI，替换 Stage 2 的 `init_from`；把 `curriculum_from` 改成 Stage 1 的运行目录，然后执行：

```bash
uv run python -m rondo.train examples/neso/stage2/config.yaml
```

同样用 Stage 2 的 step 19 state 和运行目录更新 Stage 3，再执行：

```bash
uv run python -m rondo.train examples/neso/stage3/config.yaml
```

阶段切换只继承权重和课程，重新创建 Adam、运行目录和 SwanLab 实验。`step_offset` 将三阶段日志拼到 0–131 的全局横轴；checkpoint 仍使用各阶段局部步数。三份配置还通过 `display_name` 和 `description` 在 PyTRIO 工作区标记对应阶段。阶段内部断点恢复只设置当前阶段的 `resume`，不要同时设置 `init_from` 或 `curriculum_from`。

每步采样 64 组 × 8 条轨迹，按原始轨迹分成四个 128 条优化 batch；compact 片段与所属轨迹留在同一个 batch。首版使用 PyTRIO 内置 PPO `[0.8, 1.28]`，尚未实现论文严格目标的重要性权重上限 2 和自定义归一化。

每步的 `step-XXXX/update.json` 记录各 batch 实际送训的轨迹、segment、token、loss 和 forward/optim 耗时；SwanLab 同时记录逐 session SR/reward 和逐 batch 指标。计算量与 H200 等效估算的口径见[配置文档](../../docs/configuration.md#监控与计算量台账)。

## 4. 独立 rollout / 评测

```bash
uv run python -m rondo.rollout <EVAL_CONFIG.yaml> \
  --checkpoint <STEP_SAMPLER_URI> --sessions 1
```

评测 YAML 使用独立的任务文件和生成参数。Neso 评测参数为 `temperature: 1.0`、`top_p: 0.95`、`top_k: 20`、`stop_token_ids: [248044]`、`reasoning_effort: medium`；shim 会自动加入 `<|im_end|>`（248046），不要在列表里重复。正式 benchmark 应使用 Neso 的固定评测状态，而不是这个自建训练池。

单元和离线集成测试：

```bash
uv run pytest -q
```

真实 LIBERO worker 和 27B LoRA rank 128 的小规模 PPO 更新已在本仓库环境验证。30/20/82 全阶段耗时、成功率和论文指标仍需完整训练后另行验收。
