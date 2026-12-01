# swegym_grpo：教模型修 bug

这个例子做的事情：让一个小模型去做真实的 bug 修复任务，用官方测试判分，再用 GRPO 强化学习让它越做越好。
数据、镜像、评分和 Polar 的 `swegym_slime_grpo` 完全一样，只是训练后端换成了 PyTRIO。
模型是 Qwen3.5-4B（LoRA 训练），真正动手干活的是真实的 coding agent，默认用 Codex。

## 任务是什么

数据是 SWE-Gym：293 道 Python bug 修复题，来自 11 个开源仓库（moto、pandas、MONAI 等）。每道题配一个 Docker 镜像，
里面是出题那个时刻的代码仓库和装好的环境。

流程很像让一个实习生修 bug：把 issue 原文给模型，让它通过 Codex 在镜像里读代码、改代码；改完之后，我们把它的改动
取出来，打到一个全新的干净容器里，跑官方测试。测试全过记 1 分，否则 0 分。同一道题让模型做上十几个 session，
GRPO 就从这些 session 的得分差异里学习。

要说明的是，这 293 道题是训练集，不是 SWE-bench。数据集还自带一份验证题，
来自训练集里没有的 6 个仓库；去掉 8 道镜像本身坏了的题，剩 15 道。我们拿这 15 道做测试集，检验模型是否真的学会了修 bug。

## 需要什么机器

模型不在你的机器上跑——采样、训练、存档都在 PyTRIO 的服务端，所以不需要 GPU。你的机器只负责跑容器和测试：
Linux + Docker，再加一个 PyTRIO 账号。SwanLab 用来记训练曲线，不想上传可以关掉。

建议的服务器配置：**1 TB 硬盘、32 GB 内存**。

硬盘主要花在任务镜像上：全部 293 道题的镜像压缩后约 780 GB；只想跑通示例（8 道训练题 + 15 道评测题）的话，
30 GB 左右就够。镜像默认落在系统盘，拉之前先看一眼剩余空间。

内存不随题数涨，只看同时跑几个 session。实测并发 32 训练时占 6–7 GB，但容器不设内存上限，有一个容器曾自己冲到
2.8 GB；而且评测通常基座和训练后两个一起跑，用量翻倍。32 GB 留足了余量。

时间上有个参考：73 步的训练跑了 19.3 小时，一遍评测 40–47 分钟。

## 训练结果

我们在前 8 道 moto 题上完整训了一次（2026-11-29/30，SwanLab 实验 `72gscxia`）：73 步，每步抽 4 道题、每道题让模型
做 16 遍。全部 293 道题的训练还没跑过。

模型确实学会了。训练过程中，这 8 道题的通过率从开头的 64% 一路涨到最后的 98%；"收不了尾"的 session——改对了还在
反复试、一直撞到 50 轮上限的——从每步 40 个降到 3 个。

更关键的是没见过的题做得怎么样。基座模型和训练后的模型各做一遍 15 道留出题，每道做 16 次：

| | 平均通过率（avg@16） | 至少做出一次的题（pass@16） |
|---|---|---|
| 训练前 | 13.8%（33/240） | 6/15 |
| 训练后 | **27.5%（66/240）** | **8/15** |

通过率翻了一倍：7 道题变好、8 道持平、没有一道变差。模型干活也更利落了，撞轮数上限的 session 从 65% 降到 46%。

逐题的情况（每道题做 16 次，表里是通过的次数）：

| 题目 | 训练前 | 训练后 |
|---|---|---|
| sqlfluff-1517 | 0 | 0 |
| sqlfluff-1625 | 0 | 0 |
| sqlfluff-1733 | 0 | 0 |
| sqlfluff-1763 | 0 | 0 |
| sqlfluff-2419 | 14 | 15 |
| astroid-1196 | 1 | 3 |
| astroid-1268 | 2 | 2 |
| astroid-1333 | 0 | 1 |
| astroid-1866 | 0 | 0 |
| astroid-1978 | 0 | 0 |
| pydicom-901 | 0 | 0 |
| pydicom-1256 | 1 | 13 |
| pydicom-1694 | 12 | 16 |
| marshmallow-1343 | 3 | 14 |
| marshmallow-1359 | 0 | 2 |

不过，涨幅别看得太准：只有 15 道题、每边只跑了一遍，而且涨的集中在 4 道题上（pydicom 和 marshmallow 各两道），
其余基本没动。按题重采样算，提升的 95% 置信区间是 +3 到 +27 个百分点。所以结论是：只用 8 道题训练，模型在没见过的
仓库上行为确实变好了，方向是对的；但要量出真实效果，得把 293 道题全跑一遍。

## 怎么跑

先照根目录 README 装好环境（uv、Docker、PyTRIO 登录、harnesses），然后：

```bash
docker login        # 匿名拉镜像按机器限次

# 准备任务和镜像。先取前 8 道跑通流程，机器放得下全部 293 道时去掉 --limit
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
       python examples/swegym_grpo/prepare.py --limit 8

# 准备 15 道留出题：把 --limit 8 换成 --split validation

# 不训练，先跑一轮看看基座模型的表现
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4

# 开始训练
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

评测就是拿训练后的权重再跑一轮：`rondo.rollout` 加上 `--checkpoint <weights URI>`，URI 在训练那次的
`runs/<时间>/checkpoints.jsonl` 里。每轮的统计在对应 runs 目录的 `stats.json`，配置键的含义见 `config.yaml` 和根目录 README。