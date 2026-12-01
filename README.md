<p align="center">
  <img src="assets/rondo-rl.png" width="152" alt="Rondo-RL 标志，两个珊瑚橙音符连成舒展的翅膀">
</p>

<h1 align="center">Rondo-RL</h1>

<p align="center"><strong>简体中文</strong> · <a href="./README_EN.md" lang="en">English</a></p>

看了 NVIDIA 的 [Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server) 之后，我用 [PyTRIO](https://docs.pytrio.com) 写了这个 harness RL 训练框架。它把 Codex、Claude Code、pi、OpenCode 和 DeepSeek Harness 接进同一个训练循环。[核心实现](src/) 共 **1,577 行 Python**，含注释和空行。

Rondo 是回旋曲，主旋律会一次次回来。我希望模型也能这样训练，它通过 harness 在环境里做一轮轮 rollout，从获得的 reward 中学习，再带着更新后的策略回到环境里，争取下一次做得更好一点。

目前的训练案例是 [SWE-Gym](examples/swegym_grpo/README.md)。Qwen3.5-4B 通过 Codex 修 bug，补丁交给测试打分，再用 GRPO 训练。详细的实验过程会写在 [Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab)。

[环境准备与配置说明](https://github.com/KMnO4-zx/Rondo-RL/blob/48937329fdc1924ba86bf296b5d55167e9743d1b/README.md#准备)

## 架构图

<p align="center">
  <img src="assets/architecture.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="Rondo-RL 的 harness 训练循环。Codex 在 Docker 中修改代码，Rondo 记录模型请求并测试补丁，PyTRIO 用训练样本更新 LoRA 权重，供下一轮 rollout 采样。图下方比较 Rondo-RL、verl 和 AReaL 核心包的 Python 行数。">
</p>

Rondo-RL 的核心代码只有 **1,577 行**，约为 verl 核心包（114,951 行）的 **1.37%**、AReaL 核心包（165,262 行）的 **0.95%**。行数包含注释和空行，外部 harness 的实现另计。接入新 harness 可以参考 `harness.py` 里已有的五个启动函数，修改补丁的评分规则可以从 `eval.py` 入手，两者都能沿用现有的训练循环。

<p align="center">
  <img src="assets/policy-update.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="Rondo-RL 用 PyTRIO 采样时返回的逐 token 对数概率更新策略。verl 和 AReaL 可按配置复用采样值，或在训练端对同一批 token 重算近端策略的对数概率。">
</p>

harness 每次请求模型回复时，PyTRIO **一次采样**就返回生成的 token 和各自的对数概率（logprob）。Rondo-RL 直接把这些值写进 GRPO 训练样本。verl 的 Bypass 模式和 AReaL 的同步 PPO 也可以复用采样值。在解耦模式下重算近端策略的 logprob 时，训练端会对**同一批 token** 额外做一次无梯度前向，harness 无需重跑。[verl 模式说明](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html#operating-mode-details) · [AReaL 的 PPO 实现](https://github.com/areal-project/AReaL/blob/f2cdd71b1f6ad7c37f453f3970622b4e368b0b60/areal/trainer/ppo/actor.py#L189-L212)

## 目录结构

```text
Rondo-RL/
├── pyproject.toml / uv.lock / .python-version   依赖和 Python 版本由 uv 管理
├── harnesses/                 锁定五个 harness 的版本，本体和运行时下载到这里
├── src/
│   ├── pytrio_shim/           把 PyTRIO 模型接到 harness 使用的三种 API
│   │   ├── anthropic.py       Anthropic Messages，供 Claude Code 使用
│   │   ├── responses.py       OpenAI Responses，供 Codex 使用
│   │   ├── chat.py            Chat Completions，供 pi、OpenCode 和 dsh 使用
│   │   ├── template.py        渲染 prompt，解析模型的工具调用
│   │   ├── shim.py            路由请求，采样并记录每个 session 的轨迹
│   │   └── __main__.py        单独启动网关的入口
│   └── rondo/                 Agent RL 训练循环
│       ├── train.py           同步权重、采样、更新、存档与续训
│       ├── harness.py         下载并配置五个 harness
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
