<p align="center">
  <img src="assets/rondo-rl.png" width="152" alt="Rondo-RL 标志，两个珊瑚橙音符连成舒展的翅膀">
</p>

<h1 align="center">Rondo-RL</h1>

<p align="center"><strong>简体中文</strong> · <a href="./README_EN.md" lang="en">English</a></p>

<p align="center">
  <a href="https://github.com/openai/codex"><img src="assets/harnesses/codex.png" alt="Codex" title="Codex" width="48" height="48"></a>
  <a href="https://github.com/anthropics/claude-code"><img src="assets/harnesses/claude-code.png" alt="Claude Code" title="Claude Code" width="48" height="48"></a>
  <a href="https://github.com/badlogic/pi-mono"><img src="assets/harnesses/pi.png" alt="pi" title="pi" width="48" height="48"></a>
  <a href="https://github.com/anomalyco/opencode"><img src="assets/harnesses/opencode.png" alt="OpenCode" title="OpenCode" width="48" height="48"></a>
  <a href="https://github.com/deepseek-ai/deepseek-harness"><img src="assets/harnesses/deepseek-harness.png" alt="DeepSeek Harness" title="DeepSeek Harness" width="48" height="48"></a>
  <a href="https://www.kimi.com/code"><img src="assets/harnesses/kimi-code.png" alt="Kimi Code" title="Kimi Code" width="48" height="48"></a>
</p>

看了 NVIDIA 的 [Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server) 之后，我用 [PyTRIO](https://docs.pytrio.com) 写了这个 harness RL 训练框架。它把 Codex、Claude Code、pi、OpenCode、DeepSeek Harness、Kimi Code 接进同一个训练循环。[核心实现](src/) 共 **2,090 行 Python**，含注释和空行。

Rondo 是回旋曲，主旋律会一次次回来。我希望模型也能这样训练，它通过 harness 在环境里做一轮轮 rollout，从获得的 reward 中学习，再带着更新后的策略回到环境里，争取下一次做得更好一点。

目前的训练案例是 [SWE-Gym](examples/swegym_grpo/README.md)。Qwen3.5-4B 通过 Codex 修 bug，补丁交给测试打分，再用 GRPO 训练。详细的实验过程会写在 [Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab)。

[环境准备与配置说明](https://github.com/KMnO4-zx/Rondo-RL/blob/48937329fdc1924ba86bf296b5d55167e9743d1b/README.md#准备)

## 架构图

<p align="center">
  <img src="assets/architecture.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="Rondo-RL 的 harness 训练循环。Codex 在 Docker 中修改代码，Rondo 记录模型请求并测试补丁，PyTRIO 用训练样本更新 LoRA 权重，供下一轮 rollout 采样。图下方比较 Rondo-RL、verl 和 AReaL 核心包的 Python 行数。">
</p>

Rondo-RL 的核心代码只有 **2,090 行**，约为 verl 核心包（114,951 行）的 **1.82%**、AReaL 核心包（165,262 行）的 **1.26%**。行数包含注释和空行，外部 harness 的实现另计。接入新 harness 可以参考 `harness.py` 里已有的六个启动函数，修改补丁的评分规则可以从 `eval.py` 入手，两者都能沿用现有的训练循环。

<p align="center">
  <img src="assets/policy-update.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="Rondo-RL 用 PyTRIO 采样时返回的逐 token 对数概率更新策略。verl 和 AReaL 可按配置复用采样值，或在训练端对同一批 token 重算近端策略的对数概率。">
</p>

harness 每次请求模型回复时，默认通过 PyTRIO **一次采样**返回生成的 token 和各自的对数概率（logprob）；启用思考预算时，shim 内部可能分两次采样，对 harness 仍是一次回复。Rondo-RL 直接把这些值写进 GRPO 训练样本。verl 的 Bypass 模式和 AReaL 的同步 PPO 也可以复用采样值。在解耦模式下重算近端策略的 logprob 时，训练端会对**同一批 token** 额外做一次无梯度前向，harness 无需重跑。[verl 模式说明](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html#operating-mode-details) · [AReaL 的 PPO 实现](https://github.com/areal-project/AReaL/blob/f2cdd71b1f6ad7c37f453f3970622b4e368b0b60/areal/trainer/ppo/actor.py#L189-L212)

## 思考预算与图文轨迹

配置里的 `reasoning_budget` 默认是 `null`，保持单次采样。设为小于 `max_tokens` 的正整数后，shim 会先采样思考内容；自然生成的 `</think>` 保留原 logprob，达到预算才补入闭合符，再从原始 token 前缀继续生成正文和工具调用。补入的闭合符不参与训练。比如 Neso 风格的预算是：

```yaml
max_tokens: 16384
thinking: true
reasoning_budget: 8192
```

单独启动网关也能使用这个预算：

```bash
PYTHONPATH=src uv run python -m pytrio_shim --max-tokens 16384 --reasoning-budget 8192
```

六个 harness 都启用了原生图片读取：Codex `view_image`、Claude Code `Read`、Kimi Code `ReadMediaFile`、pi/OpenCode `read`、dsh `read_image`。Responses、Chat Completions 和 Anthropic Messages 的内联 Base64 PNG/JPEG/GIF/WebP 会按原顺序处理，GIF/WebP 先转成 PNG，再组成 PyTRIO 的 `ImageChunk`。pi/dsh 紧跟工具结果的图片附件会归并到该工具结果，避免被模板当成新 user 回合而丢掉历史思考。

训练轨迹保留每张图片及其视觉 token 数，图片、工具结果和强制闭合符都没有 advantage；本地与远端 prompt 长度不一致时立即停止。历史图片被改写时会断链，不会拼进同一条训练轨迹。远程图片 URL 目前不抓取，请使用内联图片。

## 可选远程 MCP

`mcp` 默认是 `null`。需要机器人控制等远程工具时，在配置中声明 URL 和可选 headers：

```yaml
mcp:
  robot:
    url: http://host.docker.internal:18002/mcp
    headers:
      Authorization: Bearer REPLACE_WITH_SESSION_TOKEN
```

Codex、Claude Code、Kimi Code、OpenCode 和 dsh 使用各自原生配置接入。`task["mcp"]` 可以覆盖全局值，Neso 等环境可借此给每个 session 写入独立 endpoint/token；真实 token 不应提交到仓库。当前只生成远程 MCP 配置。pi 0.73.1 没有内置 MCP，需要另写扩展，给它配置 `mcp` 会直接断言失败。

## 目录结构

```text
Rondo-RL/
├── pyproject.toml / uv.lock / .python-version   依赖和 Python 版本由 uv 管理
├── harnesses/                 锁定六个 harness 的版本，本体和运行时下载到这里
├── src/
│   ├── pytrio_shim/           把 PyTRIO 模型接到 harness 使用的三种 API
│   │   ├── anthropic.py       Anthropic Messages，供 Claude Code 使用
│   │   ├── responses.py       OpenAI Responses，供 Codex 使用
│   │   ├── chat.py            Chat Completions，供 Kimi Code、pi、OpenCode 和 dsh 使用
│   │   ├── template.py        渲染 prompt，解析模型的工具调用
│   │   ├── multimodal.py      校验图片，构造图文 ModelInput 并计算视觉 token
│   │   ├── shim.py            路由请求，采样并记录每个 session 的轨迹
│   │   └── __main__.py        单独启动网关的入口
│   └── rondo/                 Agent RL 训练循环
│       ├── train.py           同步权重、采样、更新、存档与续训
│       ├── harness.py         下载并配置六个 harness
│       ├── box.py             为每个 session 启动和回收容器
│       ├── rollout.py         并发运行 harness，收集轨迹和评分
│       ├── eval.py            按任务定义运行测试，给出 0 或 1 分
│       ├── trajectory.py      拼接多轮轨迹，按同题组内得分计算 advantage
│       └── config.py          读取训练配置和任务
├── examples/
│   ├── swegym_grpo/           用 GRPO 训练模型修 bug
│   └── smoke/                 用一个小任务检查训练流程
├── runs/<时间>/               每次运行的轨迹、补丁、测试输出和统计
└── tests/                     离线单测及真实请求样例
```

## 快速开始

下面用 SWE-Gym 训练 Qwen3.5-4B 在 Codex 里修 bug。准备一台 x86_64 Linux（glibc）机器，装好 uv、Docker、Node.js 22 和 npm，确认当前用户能运行 `docker ps`。本机负责跑 Codex 容器和补丁测试，模型采样和训练用 PyTRIO 的远端算力。

```bash
git clone https://github.com/KMnO4-zx/Rondo-RL.git
cd Rondo-RL
uv sync --frozen
uv run trio login
uv run swanlab login  # 默认在线记录训练曲线，swanlab.mode 设为 offline 时可跳过
PYTHONPATH=src uv run python -m rondo.harness  # 下载 Codex 等 harness 和运行时
```

在仓库根目录运行准备脚本。默认会把 240 道训练题写入 `examples/swegym_grpo/tasks.jsonl`，并拉取对应的 Docker 镜像。用自己的 Docker Hub 账号拉镜像时，先运行 `docker login`。

**只想先试 8 道题**，可以在下面的准备命令末尾加 `--limit 8`。把示例的 `config.yaml` 复制为同目录的 `quickstart.yaml`，将 `tasks` 改为 `tasks.py`、`steps` 改为 `2`，后面的 rollout 和训练命令都换用这份配置。

```bash
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
  python examples/swegym_grpo/prepare.py
```

想先看看基座模型怎么修 bug，可以先跑一轮 rollout。这条命令抽 4 道题，每题独立尝试 4 次，只收集轨迹和评分。

```bash
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4
```

正式训练用下面这条命令，Rondo 会自动启动网关。默认配置每步取 4 道新题，每题尝试 16 次，60 步刚好跑完 240 道题。

```bash
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

第一步跑完后，可以在 `runs/<运行时间>/step-0000/` 查看补丁和测试输出。保存检查点时，Rondo 会把权重地址写入这次运行的 `checkpoints.jsonl`。[示例配置](examples/swegym_grpo/config.yaml) · [机器配置与评测方法](examples/swegym_grpo/README.md)

## 🙏 致谢

### 核心成员

- [不要葱姜蒜](https://github.com/KMnO4-zx)（项目负责人，Datawhale 成员）

### 贡献者墙

<div align=center style="margin-top: 30px;">
  <a href="https://github.com/KMnO4-zx/Rondo-RL/graphs/contributors">
    <picture>
      <source srcset="https://contrib.rocks/image?repo=KMnO4-zx/Rondo-RL&amp;columns=12" type="image/svg+xml">
      <img src="assets/contributors.svg" alt="Rondo-RL 贡献者" />
    </picture>
  </a>
</div>

## License

本项目采用 [Apache License 2.0](./LICENSE)。
