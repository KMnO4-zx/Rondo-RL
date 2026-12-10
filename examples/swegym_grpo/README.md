# swegym_grpo：教模型修 bug

这个例子做的事情：让一个小模型去做真实的 bug 修复任务，用官方测试判分，再用 GRPO 强化学习让它越做越好。
数据、镜像、评分和 Polar 的 `swegym_slime_grpo` 完全一样，只是训练后端换成了 PyTRIO。
模型是 Qwen3.5-4B（LoRA 训练），真正动手干活的是真实的 coding agent，默认用 Codex。

## 任务是什么

数据是 SWE-Gym：293 道 Python bug 修复题，来自 11 个开源仓库（moto、pandas、MONAI 等）。每道题配一个 Docker 镜像，
里面是出题那个时刻的代码仓库和装好的环境。

这次完整训练跳过了镜像较大的 MONAI（53 道），用了其余 10 个仓库的 **240 道题**。训练开始时打乱一次，每步顺序取 4 道，
60 步正好把每道题做一组。每组 16 个独立 session，合计 3,840 次 rollout。

流程很像让一个实习生修 bug：把 issue 原文给模型，让它通过 Codex 在镜像里读代码、改代码；改完之后，我们把它的改动
取出来，打到一个全新的干净容器里，跑官方测试。测试全过记 1 分，否则 0 分。同一道题让模型做上十几个 session，
GRPO 就从这些 session 的得分差异里学习。

要说明的是，这 293 道题是训练集，不是 SWE-bench。数据集还自带一份验证题，
来自训练集里没有的 6 个仓库；去掉 8 道镜像本身坏了的题，剩 15 道。我们拿这 15 道做测试集，检验模型是否真的学会了修 bug。

## 需要什么机器

模型不在你的机器上跑——采样、训练、存档都在 PyTRIO 的服务端，所以不需要 GPU。你的机器只负责跑容器和测试：
x86_64 Linux + Docker，再加一个 PyTRIO 账号。SwanLab 用来记训练曲线，不想上传可以关掉。

建议的服务器配置：**1 TB 硬盘、32 GB 内存**。

硬盘主要花在任务镜像上：全部 293 道题的镜像压缩后约 780 GB；只想跑通示例（8 道训练题 + 15 道评测题）的话，
30 GB 左右就够。镜像默认落在系统盘，拉之前先看一眼剩余空间。

内存不随题数涨，只看同时跑几个 session。实测并发 32 训练时占 6–7 GB，但容器不设内存上限，有一个容器曾自己冲到
2.8 GB；而且评测通常基座和训练后两个一起跑，用量翻倍。32 GB 留足了余量。

这次服务器开了 32 个并发 session，60 步训练跑了 20 小时 16 分钟。

## 240 道题训完 60 步，效果怎么样？

测试集有 15 道题。我们拿第 30 步和第 60 步的 Qwen3.5-4B 各跑一遍，每题试 16 次，每个检查点共 240 次尝试。Base 沿用之前在这组题上的成绩。

下表来自关闭显式思考模式的实验。示例配置通过 `config.yaml` 中的 `thinking` 控制训练和评测是否开启 thinking（默认 `true`）；开启时，每轮的 `max_tokens` 由思考、正文和工具调用共用。

| Qwen3.5-4B | avg@16 · 通过的尝试 | pass@16 · 至少解出一次的题 |
| --- | ---: | ---: |
| Base | 13.8%（33/240） | 40.0%（6/15） |
| 第 30 步 | 25.0%（60/240） | 60.0%（9/15） |
| 第 60 步 | **31.7%（76/240）** | **60.0%（9/15）** |

![测试集的整体成绩和 15 道题各自的通过次数。灰色、浅蓝和深蓝依次是 Qwen 的 Base、第 30 步和第 60 步，橙色是 hy4-flash。](./images/08-eval-progress.png)

训完以后，同样试 240 次，Qwen 比 Base 多修对了 **43 次**，avg@16 提高了 **17.9 个百分点**。逐题看，9 道题的通过次数增加，另外 6 道在两次评测里都是 0/16。涨得最多的是 `marshmallow-1343`，从 3/16 到了 15/16。

第 30 步和第 60 步都解出了同样的 9 道题，再看每题的 16 次尝试就能看到后半程的变化。比如 `pydicom-1256` 从 4/16 涨到 10/16，`astroid-1333` 从 3/16 回落到 1/16。合起来，最后 30 步又多过了 **16 次**。

## 怎么跑

先照根目录 README 装好环境（uv、Docker、PyTRIO 登录、harnesses），然后：

```bash
docker login        # 匿名拉镜像按机器限次

# 准备完整训练用的 240 道题及其镜像
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
       python examples/swegym_grpo/prepare.py

# 准备测试集时，在上一条命令末尾加 --split validation

# 可选：从训练题里抽 4 道做 rollout，看看基座模型怎么修，每题试 4 次
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4

# 训练 60 步，每步 4 道新题
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

只想先试 8 道时，准备命令加 `--limit 8`。在同目录复制一份 `config.yaml`，把 `tasks` 设为 `tasks.py`、`steps` 设为 `2`，用这份配置跑。回到完整训练时，再运行一次不带 `--limit` 的准备命令。

要复现上表的成绩，先用 `--split validation` 准备测试集里的 15 道题。在同目录复制一份 `tasks.py`，让它读 `tasks.validation.jsonl`。再复制一份配置，让 `tasks` 指向这份脚本，设 `tasks_per_step: 15` 和 `sessions_per_task: 16`，用 `rondo.rollout` 跑这份配置。评测训练后的模型时加 `--checkpoint <weights URI>`，URI 在训练那次的 `runs/<时间>/checkpoints.jsonl` 里。

每轮的统计在对应 runs 目录的 `stats.json`，配置键的含义见 [config.yaml 参数说明](../../docs/configuration.md)。
