<p align="center">
  <img src="assets/rondo-rl.png" width="152" alt="Two coral notes joined in the shape of a wing">
</p>

<h1 align="center">Rondo-RL</h1>

<p align="center"><a href="./README.md" lang="zh-CN">简体中文</a> · <strong>English</strong></p>

After reading about NVIDIA’s [Polar](https://github.com/NVIDIA-NeMo/ProRL-Agent-Server), I built Rondo-RL with [PyTRIO](https://docs.pytrio.com) to train language models through coding agent harnesses. Codex, Claude Code, pi, OpenCode, and DeepSeek Harness all plug into the same training loop. The [core implementation](src/) is **1,577 lines of Python**, including comments and blank lines.

In a rondo, the main theme keeps coming back. That’s how I want the model to learn. It runs a rollout through the harness, learns from the reward, and returns to the environment with an updated policy to try again.

The training example is [SWE-Gym](examples/swegym_grpo/README.md) (in Chinese). Qwen3.5-4B uses Codex to fix bugs. Tests score its patches, and GRPO uses those scores to update the model. I’ll write up the experiments in [Agentic RL Lab](https://github.com/datawhalechina/agentic-rl-lab).

[Setup and configuration guide (in Chinese)](https://github.com/KMnO4-zx/Rondo-RL/blob/48937329fdc1924ba86bf296b5d55167e9743d1b/README.md#准备)

## Architecture

<p align="center">
  <img src="assets/architecture-en.svg" width="80%" style="display: block; width: 80%; height: auto; margin: 0 auto;" alt="The Rondo-RL harness training loop. Codex edits code in Docker, Rondo records model calls and tests the patch, and PyTRIO updates the LoRA weights for the next rollout. The figure also compares Python line counts for the Rondo-RL, verl and AReaL packages.">
</p>

## Repository layout

```text
Rondo-RL/
├── pyproject.toml / uv.lock / .python-version   Dependencies and Python version, managed by uv
├── harnesses/                 Pins for all five harnesses and their downloaded tools and runtimes
├── src/
│   ├── pytrio_shim/           Exposes a PyTRIO model through three APIs
│   │   ├── anthropic.py       Anthropic Messages for Claude Code
│   │   ├── responses.py       OpenAI Responses for Codex
│   │   ├── chat.py            Chat Completions for pi, OpenCode, and dsh
│   │   ├── template.py        Renders prompts and parses tool calls
│   │   ├── shim.py            Routes requests, samples responses, and records each session
│   │   └── __main__.py        Runs the gateway on its own
│   └── rondo/                 Agent RL training loop
│       ├── train.py           Syncs weights, runs rollouts and updates, saves and resumes training
│       ├── harness.py         Downloads and configures the five harnesses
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

## 🙏 Acknowledgments

### Core team

- [不要葱姜蒜](https://github.com/KMnO4-zx) (project lead, Datawhale member)

### Contributors

<div align=center style="margin-top: 30px;">
  <a href="https://github.com/KMnO4-zx/Rondo-RL/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=KMnO4-zx/Rondo-RL&amp;columns=12" alt="Rondo-RL contributors" />
  </a>
</div>

## License

Rondo-RL is licensed under the [Apache License 2.0](./LICENSE).
