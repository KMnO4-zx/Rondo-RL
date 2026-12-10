<p align="center">
  <img src="assets/rondo-rl.png" width="152" alt="Two coral notes joined in the shape of a wing">
</p>

<h1 align="center">Rondo-RL</h1>

<p align="center"><a href="./README.md" lang="zh-CN">简体中文</a> · <strong>English</strong></p>

<p align="center">
  <a href="https://github.com/openai/codex"><img src="assets/harnesses/codex.png" alt="Codex" title="Codex" width="48" height="48"></a>
  <a href="https://github.com/anthropics/claude-code"><img src="assets/harnesses/claude-code.png" alt="Claude Code" title="Claude Code" width="48" height="48"></a>
  <a href="https://github.com/badlogic/pi-mono"><img src="assets/harnesses/pi.png" alt="pi" title="pi" width="48" height="48"></a>
  <a href="https://github.com/anomalyco/opencode"><img src="assets/harnesses/opencode.png" alt="OpenCode" title="OpenCode" width="48" height="48"></a>
  <a href="https://github.com/deepseek-ai/deepseek-harness"><img src="assets/harnesses/deepseek-harness.png" alt="DeepSeek Harness" title="DeepSeek Harness" width="48" height="48"></a>
  <a href="https://www.kimi.com/code"><img src="assets/harnesses/kimi-code.png" alt="Kimi Code" title="Kimi Code" width="48" height="48"></a>
</p>

After reading about NVIDIA’s [Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server), I built Rondo-RL with [PyTRIO](https://docs.pytrio.com) to train language models through coding agent harnesses. Codex, Claude Code, pi, OpenCode, DeepSeek Harness, Kimi Code all plug into the same training loop. The [core implementation](src/) is **2,095 lines of Python**, including comments and blank lines.

In a rondo, the main theme keeps coming back. That’s how I want the model to learn. It runs a rollout through the harness, learns from the reward, and returns to the environment with an updated policy to try again.

The training example is [SWE-Gym](examples/swegym_grpo/README.md) (in Chinese). Qwen3.5-4B uses Codex to fix bugs. Tests score its patches, and GRPO uses those scores to update the model. I’ll write up the experiments in [Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab).

[Setup](#quick-start) · [Configuration reference (in Chinese)](docs/configuration.md)

## Architecture

<p align="center">
  <img src="assets/architecture-en.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="The Rondo-RL harness training loop. Codex edits code in Docker, Rondo records model calls and tests the patch, and PyTRIO updates the LoRA weights for the next rollout. The figure also compares Python line counts for the Rondo-RL, verl and AReaL packages.">
</p>

Rondo-RL’s core is just **2,095 lines of Python**, about **1.82%** of the line count of verl’s core package (114,951 lines) and **1.26%** of AReaL’s (165,262 lines). The counts include comments and blank lines, with external harness code counted separately. The six launch functions in `harness.py` show how to add a harness, and `eval.py` defines how patches are scored. You can change either part and reuse the existing training loop.

<p align="center">
  <img src="assets/policy-update-en.svg" width="90%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="Rondo-RL updates its policy using the per-token log probabilities PyTRIO returns during sampling. Depending on the configuration, verl and AReaL can reuse those values or have the trainer recompute log probabilities for the same tokens under the proximal policy.">
</p>

When a harness asks the model for a reply, PyTRIO normally returns the generated tokens and their log probabilities (logprobs) in **one sampling call**. With a reasoning budget enabled, the shim may make two internal sampling calls while still presenting one reply to the harness. Rondo-RL writes those values directly into its GRPO training samples. verl’s Bypass mode and AReaL’s synchronous PPO can also reuse rollout logprobs. When either framework recomputes logprobs under the proximal policy in decoupled mode, the trainer makes one extra forward pass over **the same tokens** with gradients disabled. The harness doesn’t need to run again. [verl’s operating modes](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html#operating-mode-details) · [AReaL’s PPO implementation](https://github.com/areal-project/AReaL/blob/f2cdd71b1f6ad7c37f453f3970622b4e368b0b60/areal/trainer/ppo/actor.py#L189-L212)

## Repository layout

```text
Rondo-RL/
├── pyproject.toml / uv.lock / .python-version   Dependencies and Python version, managed by uv
├── harnesses/                 Pins for all six harnesses and their downloaded tools and runtimes
├── src/
│   ├── pytrio_shim/           Exposes a PyTRIO model through three APIs
│   │   ├── anthropic.py       Anthropic Messages for Claude Code
│   │   ├── responses.py       OpenAI Responses for Codex
│   │   ├── chat.py            Chat Completions for Kimi Code, pi, OpenCode, and dsh
│   │   ├── template.py        Renders prompts and parses tool calls
│   │   ├── multimodal.py      Validates images and builds visual-token-aligned ModelInputs
│   │   ├── shim.py            Routes requests, samples responses, and records each session
│   │   └── __main__.py        Runs the gateway on its own
│   └── rondo/                 Agent RL training loop
│       ├── train.py           Syncs weights, runs rollouts and updates, saves and resumes training
│       ├── harness.py         Downloads and configures the six harnesses
│       ├── box.py             Starts and cleans up a container for each session
│       ├── rollout.py         Runs harness sessions in parallel and collects traces and scores
│       ├── eval.py            Runs the task’s tests and returns a reward of 0 or 1
│       ├── trajectory.py      Joins turns into traces and computes advantages within each task group
│       └── config.py          Loads training settings and tasks
├── examples/
│   ├── swegym_grpo/           Trains a model to fix bugs with GRPO
│   └── smoke/                 Checks the training loop with a small task
├── runs/<timestamp>/          Per-run traces, patches, test output, and statistics
└── tests/                     Offline unit tests and recorded API requests
```

## Quick start

This example trains Qwen3.5-4B to fix SWE-Gym bugs with Codex. On an x86_64 Linux host with glibc, install uv, Docker, Node.js 22, and npm. Check that your user account can run `docker ps`. The host runs the Codex containers and tests the patches. PyTRIO handles model sampling and training remotely.

```bash
git clone https://github.com/KMnO4-zx/Rondo-RL.git
cd Rondo-RL
uv sync --frozen
uv run trio login
uv run swanlab login  # For online tracking. Skip if you set swanlab.mode to offline.
PYTHONPATH=src uv run python -m rondo.harness  # Download the harnesses (including Codex) and their runtimes
```

Run the preparation script from the repository root. By default, it writes 240 training tasks to `examples/swegym_grpo/tasks.jsonl` and pulls their Docker images. If you want to use your Docker Hub account, run `docker login` first.

**For an 8-task trial**, add `--limit 8` to the command below. Copy `examples/swegym_grpo/config.yaml` to `quickstart.yaml` in the same directory. In the copy, set `tasks` to `tasks.py` and `steps` to `2`. Use `examples/swegym_grpo/quickstart.yaml` in the rollout and training commands below.

```bash
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
  python examples/swegym_grpo/prepare.py
```

To see how the base model fixes bugs before training, you can run one round of rollouts. This command samples 4 tasks and runs 4 independent attempts per task, recording the traces and scores.

```bash
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4
```

Start GRPO training with the command below. Rondo starts the gateway automatically. The default configuration uses 4 new tasks per step and 16 attempts per task, covering all 240 tasks in 60 steps.

```bash
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

After the first step, you can inspect the patches and test output in `runs/<timestamp>/step-0000/`. Each time Rondo saves a checkpoint, it records the weights URI in the run’s `checkpoints.jsonl` file. [Example configuration](examples/swegym_grpo/config.yaml) · [Hardware requirements and evaluation (in Chinese)](examples/swegym_grpo/README.md)

## 🙏 Acknowledgments

### Core team

- [不要葱姜蒜](https://github.com/KMnO4-zx) (project lead, Datawhale member)

### Contributors

<div align=center style="margin-top: 30px;">
  <a href="https://github.com/KMnO4-zx/Rondo-RL/graphs/contributors">
    <picture>
      <source srcset="https://contrib.rocks/image?repo=KMnO4-zx/Rondo-RL&amp;columns=12" type="image/svg+xml">
      <img src="assets/contributors.svg" alt="Rondo-RL contributors" />
    </picture>
  </a>
</div>

## License

Rondo-RL is licensed under the [Apache License 2.0](./LICENSE).
