# swegym_grpo：在 SWE-Gym 上做 GRPO

和 Polar 的 `swegym_slime_grpo` 用同一份数据、同一批镜像、同一套评分，训练后端换成了 PyTRIO。

这份 README 讲三件事：这道题是什么、要多少机器（§1）；怎么启动训练和评测（§2）；我们跑出来的结果（§3）。
配置每个键的含义、存档与续训、harness 的配方在根目录的 README 里，这里不重复。

## 1. 任务情况

### 1.1 数据

数据是 SWE-Gym 的 293 道 Python bug 修复题，来自 11 个仓库。每道题一个镜像，里面是出题那个 commit 的仓库
（`/testbed`）和装好依赖的 conda 环境 `testbed`。给模型的是 issue 的原文，它在仓库里改代码；rondo 取出它的 patch，
带到同一个镜像的干净容器里打上，跑官方的测试脚本，列出的测试全过记 reward 1，否则 0。同一道题的
`sessions_per_task` 个 session 是 GRPO 的一组。

| | 293 道题 |
|---|---|
| 仓库 | moto 71、pandas 61、MONAI 53、dask 29、mypy 27、dvc 24、conan 12、pydantic 7、hydra 5、bokeh 2、modin 2 |
| 镜像 | `xingyaoww/sweb.eval.x86_64.<instance_id 转小写、`__` 换成 `_s_`>:latest`，一个不少都在 Docker Hub 上 |
| 压缩后的大小 | 合计约 780 GB；最小的 1.0 GB，最大的 8.2 GB。MONAI 的 53 个就占 340 GB，pandas 的 61 个占 200 GB |

这个例子把项目里的每一环都用上了：第三方的任务镜像、harness 挂载、取 patch、官方测试评分、GRPO 更新、
SwanLab、存档和续训。

**和 SWE-bench 的关系**：SWE-bench 是评测基准，2 294 道题来自 django、sympy 等 12 个仓库，常用的人工筛选子集
Verified 是 500 道。这里的 293 道不是 SWE-bench，是 SkyRL 从 SWE-Gym（约 2 400 道训练题）里取出来的训练集。
两边题目的格式和评分方式一样，仓库没有交集，所以在这 293 道上的通过率不能叫 SWE-bench 分数。

**留出题**：数据集里还有一份 `validation.parquet`，23 道题来自训练集里没有的 6 个仓库（sqlfluff、pvlib、astroid、
pydicom、marshmallow、pyvista），本身就是 SWE-bench 的题，拿来当留出题。其中 8 道的官方镜像坏了，标准答案也得 0 分
（§2.2），`prepare.py` 的 `BROKEN` 列着，不要；剩下 15 道（sqlfluff 5、astroid 5、pydicom 3、marshmallow 2）用来评测。

### 1.2 评分怎么算

`prepare.py` 给每道题的任务写的是第二种 `test`（根目录 README"任务怎么定义"里的 ②）：

```python
{"id": "getmoto__moto-7365",
 "instruction": "<issue 原文>",
 "image": "xingyaoww/sweb.eval.x86_64.getmoto_s_moto-7365:latest",
 "repo": "/testbed",
 "setup": "export PATH=/opt/miniconda3/envs/testbed/bin:$PATH",
 "test": {"script": "<官方的 eval.sh>", "fail_to_pass": [...], "pass_to_pass": [...]}}
```

`rondo/eval.py` 的流程：

1. session 结束，在它的容器里 `git add -A && git diff --cached --binary` 取出 patch。空 patch → reward 0。
2. 用同一个镜像另开一个干净容器，`git apply` 打上。打不上 → reward 0。
3. 跑评分脚本。官方的脚本会先把测试文件恢复原样、打上这道题的测试补丁、重装仓库，再跑 `pytest -rA`。
4. 读输出里的汇总行：`fail_to_pass` 和 `pass_to_pass` 列出的测试都是 PASSED 或 XFAIL → reward 1，否则 0。

另开干净容器，是因为 agent 可能改过测试文件或环境，在它自己的容器里跑测试不可信。

**和官方判分不同的两处：**

- **没跑到的测试算不通过。** 官方把输出里没有的测试当作通过；这里当作没跑到。
  不然 agent 把测试删掉，或者让 pytest 收集不到测试，就能白拿 reward。
- **被截断的测试名按前缀对。** 数据集里的测试名是把日志行按空格切出来的一段，参数化用例的 id 里有空格时
  只剩前半截：`test_brackets[(job_id` 对应的是 `test_brackets[(job_id = :id) and start_date = :sk]`。
  这样的名字（`PASS_TO_PASS` 里约 3900 个，`FAIL_TO_PASS` 里 10 个）按前缀匹配，并且要求完整的 id
  在截断处正好是空格。一个截断名可能对应好几个用例，都要通过。截断后的名字可能正好以 `]` 收尾，分不出是不是截断的
  （validation 的 sqlfluff-1517：`…bits[OFFSET(0)] + 7]` 只留下 `…bits[OFFSET(0)]`），所以只看"完整 id 在这个名字
  之后正好是空格"这一条。

### 1.3 需要的资源

本机不跑模型：采样、更新、存档都在 PyTRIO 上，所以不需要 GPU。本机出的是磁盘、内存和 CPU。
用量是 2026-12-01 实测的：Codex，并发 32，每 5 秒左右读一次进程的 `/proc` 和 `docker stats`。
样本是两轮：15 道留出题的 60 个 session（只 rollout），8 道 moto 题的 64 个 session（`rondo.train` 的第一步）。

**磁盘**

| 放什么 | 在哪 | 只训练：8 道 moto 题 | 再加 15 道留出题做评测 | 全部 293 道 |
|---|---|---|---|---|
| 任务镜像 | Docker 的数据盘 | 8.3 GB | 再加 17.4 GB | 压缩后约 780 GB，落盘的大小没量过 |
| harness 本体、两份 Node | 仓库的 `harnesses/` | 3.2 GB | 同左 | 同左 |
| Python 环境 | `.venv`；生成评分脚本的临时环境在 uv 的缓存里 | 0.3 GB + 0.35 GB | 同左 | 同左 |
| 数据集、tokenizer | Hugging Face 的缓存 | 2 MB + 20 MB | 同左 | 同左 |
| 每次运行的输出 | `runs/` | 训练约 0.2 MB 每个 session；只 rollout 约 0.5 MB 每个 | 同左 | 同左 |
| 存档 | PyTRIO 账号上，不占本机 | 每份 1.3 GB | — | — |

只训练 8 道题一共约 12 GB，加上评测约 30 GB。镜像在 Docker 的数据盘上，默认是系统盘，拉之前看一眼放不放得下
（`docker info -f '{{.DockerRootDir}}'` 是它的位置）。Docker Hub 报的是压缩后的大小，落盘的是解压后的层，同一个仓库的
镜像共用其中大部分：8 道 moto 题压缩后合计约 9 GB，落盘 8.3 GB（第一个 2.9 GB，之后每个再加 0.75 GB）；
15 道留出题落盘 17.4 GB。本地已有的镜像 `rollout` 不会再拉，所以训练时平时不联网。

**内存**

内存和题数无关，只看同时跑几个 session（`concurrency`），以及一个 rondo 进程一次管多少个 session。

| 谁在用 | 并发 32 时实测 |
|---|---|
| session 容器（harness，加上模型在里面跑的命令） | 单个的峰值：中位数 110–145 MiB，九成不到 250 MiB；32 个同时活着时合计中位数 2.7–3.2 GiB |
| 评分容器 | 单个 85–240 MiB，最多 6 个同时跑，合计不到 1 GiB |
| `docker` 客户端 | 每个跑着的 session 一个 `docker exec` 进程，约 30 MiB；32 个合计 1.0 GiB |
| `rondo.train` | 启动 0.3 GiB，之后每个 session 约 10 MiB：一步 64 个 session 的 rollout 快结束时 0.9 GiB。更新那一段没量 |
| `rondo.rollout`（只 rollout、评测） | 启动 0.3 GiB，之后每个 session 约 15 MiB（它把请求体也留在内存里，训练时不留）：60 个 session 结束时 1.2 GiB；240 个 session 的评测约 4 GiB（按前面的用量推算） |

- Rondo 不给容器设内存上限，模型跑的命令要多少是多少：124 个 session 里有一个的容器涨到了 2.8 GiB，其余不到 0.4 GiB。
  机器要留出这种余量。
- `concurrency` 调小时，前三行按比例减小，后两行不变。两个评测同时跑（基座和训练后的权重各一个进程）时，全部算两份。
  换 harness 时容器那两行会变，另外四个 harness 的用量没量过。
- 照这些用量算，默认配置（`concurrency: 16`）训练时占 3–5 GB，240 个 session 的评测占 6 GB 左右。
  这是算出来的，没在小的机器上跑过。

**CPU**：并发 32 时，容器合计的中位数是 1–2 核（moto 题 1.2，留出题 2.3），九成的采样不到 12 核，峰值 15 核；
rondo 进程平均 0.2–0.3 核。harness 大部分时间在等模型回话。核数少的机器没试过。

**时间**：73 步那次训练（每步 64 个 session，并发 32）一步中位数 16.5 分钟，一共 19.3 小时；240 个 session 的评测一遍 40–47 分钟。

**账号**：PyTRIO（模型、训练、存档都在上面）。SwanLab 不想联网就把它换成 `offline` 或 `disabled`。

## 2. 怎么启动

### 2.1 准备（只做一次）

先照根目录 README 的"准备"装好 uv、Docker、PyTRIO 的登录和 `harnesses/`。然后：

```bash
docker login        # 要拉很多镜像。匿名的拉取按机器限次，几个人共用一台机器时额度是大家分的

# 训练题：先只取前 8 道，把全流程跑通
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
       python examples/swegym_grpo/prepare.py --limit 8

# 留出题（要做评测才需要）：15 道
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
       python examples/swegym_grpo/prepare.py --split validation
```

`prepare.py` 做四件事：

1. 下数据集 `NovaSky-AI/SkyRL-v0-293-data`，读它的 `train.parquet`（`--split validation` 读 `validation.parquet`）。
2. 调官方 harness 的 `make_test_spec(instance).eval_script`，给每道题生成评分脚本。
3. 写 `tasks.jsonl`（不进 git；`--split validation` 写的是 `tasks.validation.jsonl`）：每道题一行，
   `instruction` 是 issue 的原文。数据集里附带的标准答案 `patch` 不写进去，只有 §2.2 的 `--verify` 用它。
4. `docker pull` 用到的镜像。

**为什么要 `--with`**：官方 harness（SWE-bench 的 SWE-Gym 分支）不在 PyPI 上，依赖也多，只在生成评分脚本时用一次，
所以临时装上，不进项目的依赖。
**为什么要 `--limit 8`**：镜像太大。前 8 道都是 moto 的题（数据集按仓库排），落盘 8.3 GB。先用它把全流程跑通，
机器放得下全部 293 个镜像时，去掉 `--limit` 就是正式的准备。

### 2.2 先让评分自己证明自己（不涉及模型）

```bash
uv run --with "swegym @ git+https://github.com/SWE-Gym/SWE-Bench-Package.git@16dd480cce9b27bf111a362d280881c6def5d2a7" \
       python examples/swegym_grpo/prepare.py --limit 8 --verify
```

把每道题标准答案的 patch 走一遍和 rollout 完全相同的评分流程：打进容器 → 取出 patch → 干净容器里打上 →
跑评分脚本 → 判分。标准答案必须都得 1，不然是评分有问题，先修它，再去跑模型。

每道题打一行 `<reward>  <instance_id>`，有一道不是 1 就以非零退出码结束，并指出是哪几道。
每道题的 patch 和测试输出留在 `runs/<时间>-verify/`。

验过的记录：

- 2026-11-27，train 的前 8 道 moto 题：都是 1。其余 285 道的镜像本机放不下，没验。
- 2026-11-30，validation：第一次 23 道里 9 道没得 1，分两种原因。
  1 道（sqlfluff-1517）是 Rondo 判分对截断测试名的规则漏了一种写法，已修（§1.2）。
  8 道是官方镜像本身坏了，标准答案也得 0 分，谁都做不出来：pvlib 的 5 道，镜像 2025-05 重新构建过，环境里
  numpy 是 2.x，而那个版本的代码还在用 `np.Inf`，一 import 就报错；pydicom 的 1139、1413，pytest 是 8.x，测试里
  nose 风格的 `setup()` 不再被调用；pyvista-4315，镜像里没有 `libGL.so.1`，vtk 导不进来。
  这 8 道进了 `BROKEN`。修完判分再验一遍：剩下 15 道（sqlfluff 5、astroid 5、pydicom 3、marshmallow 2）都是 1。

### 2.3 只 rollout

```bash
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.yaml --sessions 4
```

用基座模型跑一轮（随机抽 4 道题 × 4 个 session），不训练。看三件事：harness 在这些镜像里能不能启动、每个 session 是不是
正常结束或者超时被杀、有 patch 的 session 是不是都被评了分。

每个 session 的东西都在 `runs/<时间>/step-0000/` 里，按 session id 命名：`.trace.jsonl` 是每一轮的回复和工具调用，
`.patch.diff` 是它最后留下的改动，`.test.txt` 是评分时的测试输出，`.result.json` 里有 reward、轮数和结束原因。
整轮的统计（平均 reward、reward 全相同的组占多少、轨迹有没有断）在 `runs/<时间>/stats.json`，终端上也打一份。

`--sessions 4` 太少，看不出一道题的通过率；要和训练后对比，至少每道题十几个 session（基线见 §3.1）。
`rondo.rollout` 每跑一次随机抽 `tasks_per_step` 道题、每道题考 `sessions_per_task` 个 session（命令行的 `--sessions` 可以覆盖）；想一次把 8 道题都考到，
就另存一份配置把 `tasks_per_step` 设成 8（§2.5）。

**大多数 session 会撞上 `max_turns: 50`。** 模型常常读代码读到第 50 轮还没动手，或者改对了还在反复试。
撞上上限的 session 照样取它的改动来评分：其中一半多是对的，不到两成什么都没改。
`result.json` 里记着 `"failed": "turn limit"`。只有超时的 session 不评分，reward 记 0。

### 2.4 训练

```bash
PYTHONPATH=src uv run python -m rondo.train examples/swegym_grpo/config.yaml
```

`config.yaml` 默认每步 4 道题 × 16 个 session，一共 73 步（把 293 道题过一轮）。只有 8 道题的机器上先改小，比如
`steps: 16`、`tasks_per_step: 2`、`save_every: 4`。先跑几步，中途 Ctrl+C，再把 `resume` 填成终端里打出来的
`runs/<时间>` 接着跑一次，确认存档和续训是通的。最后去掉 `prepare.py` 的 `--limit` 准备全部 293 道题，再正式训练。

- **reward**：每个 session 按它留下的改动评分，1 或 0，算法见 §1.2；超时的记 0。
  同一组 16 个 session 的 reward 全相同时，这道题这一步没有梯度（`rollout/zero_variance_groups` 记的是这种组的比例）。
  基座模型已经做满的题（比如 moto-7023）每一组都是这样，拿来训练没有用。
- **学习率**：`lr: 4.0e-5`。这里是 LoRA（rank 32）+ Adam，不是 Polar 的全参数训练：toy 任务上标定过，`4e-5` 五次更新学会，
  `1e-6` 这种全参数训练的值几十步内看不出变化。PyTRIO 自己的 GRPO 示例对这个模型用的也是 `4e-5`。
- **每步多久**：session 分批跑（每批 `concurrency` 个），跑完再由 PyTRIO 对这一步的全部序列做一次前向反向。
  2026-11-27 实测（并发 16，32 个 session 分两批）：rollout 6–8.5 分钟，远端更新 4–7 分钟（32 条序列共 67–96 万 token），
  一步 11–15 分钟。默认配置一步是 64 个 session，照这个速度一步半小时左右，73 步得跑一天多；并发 32 的 73 步那次，
  一步中位数 16.5 分钟。
- **存档**：每 `save_every` 步存一份，`runs/<时间>/checkpoints.jsonl` 里一行一份，`weights` 字段
  （`trio://…/sampler_weights/…`）就是评测时 `--checkpoint` 要的。每份是 state（带优化器状态，0.92 GB）加 weights
  （0.36 GB），存在 PyTRIO 账号上，永不过期：默认的 `save_every: 1` 跑完 73 步是 94 GB，步数多时把它调大
  （2026-11-29 的 73 步用的是 6，一共 13 份、约 17 GB）。

### 2.5 评测

评测就是拿某一步的权重，在和基线同样的条件下再 rollout 一遍，比通过率。要考训练时没见过的题才看得出是学会了修这类
bug，还是只记住了见过的题：数据集自带的 validation split 就是现成的留出题，用 §1 的 15 道（镜像没坏的）。
`prepare.py --split validation` 写出 `tasks.validation.jsonl` 之后，在例子的目录里另存两份文件。

一是读它的加载器 `tasks.validation.py`，照 `tasks.py` 写，换个文件名：

```python
import json
from pathlib import Path

tasks = [json.loads(line) for line in Path(__file__).with_name("tasks.validation.jsonl").read_text().splitlines()]
```

二是评测用的配置，比如 `config.eval.yaml`：从 `config.yaml` 复制一份（键都是必填的，都留着），只改三处。

| 键 | 填什么 |
|---|---|
| `tasks` | `tasks.validation.py` |
| `tasks_per_step` | 要考的题数。`rondo.rollout` 每次从列表里随机抽这么多道，要全考就填列表的总数（这里是 15） |
| `sessions_per_task` | 每道题考几次，也就是下面 avg@k、pass@k 里的 k（我们用的是 16） |

基座和训练后的权重各跑一次，同时跑的话各占一个端口：

```bash
# 基座模型（训练前）
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.eval.yaml --port 9000

# 训练后的权重：<weights URI> 在训练那次的 runs/<时间>/checkpoints.jsonl 里，取要评的那一步的 weights
PYTHONPATH=src uv run python -m rondo.rollout examples/swegym_grpo/config.eval.yaml --checkpoint <weights URI> --port 9001
```

考训练过的题也是这样，把 `tasks` 换回 `tasks.py`、`tasks_per_step` 设成 8。两次评测除了权重，配置必须一样。

结果在 `runs/<时间>/step-0000/`：每个 session 一份 `*.result.json`（`reward`、`turns`、结束原因），整轮的统计在
`runs/<时间>/stats.json`。报两个数：**avg@k** 是每道题 k 个 session 的平均通过率（每道题的 session 数一样时，
就是 `stats.json` 里的 `rollout/reward_mean`）；**pass@k** 是 k 个里至少一个通过就算这道题过了。
两个都写成百分比，括号里带分子/分母。按题数一遍：

```bash
uv run python - runs/<时间> <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path

passed, total = Counter(), Counter()
for path in Path(sys.argv[1]).glob("step-0000/*.result.json"):
    r = json.loads(path.read_text())
    total[r["task"]] += 1
    passed[r["task"]] += r["reward"] > 0
for task in sorted(total):
    print(f"{task:<28}{passed[task]:>3}/{total[task]}")
p, n = sum(passed.values()), sum(total.values())
solved = sum(passed[t] > 0 for t in total)
print(f"avg@{n // len(total)} {p / n:.1%} ({p}/{n})   pass@{n // len(total)} {solved / len(total):.1%} ({solved}/{len(total)})")
EOF
```

## 3. 跑过的结果

两次训练都只在 8 道 moto 题的规模上跑过，harness 都是 Codex；全部 293 道题按默认配置的训练还没跑过。

| | 训练 | 评测 | 结果 |
|---|---|---|---|
| 2026-11-27/28 | 5 道题，16 步 | 3 道 moto 留出题 | 没测出可靠的提升 |
| 2026-11-29/30 | 8 道题，73 步 | 15 道 SWE-bench 留出题 | avg@16 13.8% → 27.5%，pass@16 40.0% → 53.3% |

### 3.1 基座模型的基线（只 rollout）

| | 过/总 | 平均通过率 |
|---|---|---|
| 8 道 moto 题，每道 16 个 session（2026-11-27） | 77/128 | 60% |
| 15 道留出题，每道 16 个 session（2026-11-30） | 33/240 | 13.8% |

moto 的 8 道逐题是（过/16）：4950 8、4986 13、5072 8、5865 11、6159 6、6178 8、7023 16、7365 7。
留出题对基座模型难得多，15 道里有 9 道一次都没做出来。

### 3.2 第一次：5 道题、16 步

5 道题拿来训练（4986、5072、5865、6159、7365），3 道留出来只在评测里出现（4950、6178、7023）。
`steps: 16`、`tasks_per_step: 2`、`lr: 4e-5`、`save_every: 4`，一共 16 次更新。第 3 步存档之后 Ctrl+C
（退出码 130，3 秒退出，没有残留容器），填上 `resume` 从第 4 步训到第 15 步，SwanLab 上是同一个实验。
最后拿第 15 步的权重把 8 道题各评 16 个 session，和 §3.1 的基线比：

| 过/总 | 基座 | 训练 16 步之后 |
|---|---|---|
| 训练过的 5 道 | 45/80 | 49/80 |
| 留出的 3 道 | 32/48 | 33/48 |
| 每道题（过/16） | 4986 13、5072 8、5865 11、6159 6、7365 7、4950 8、6178 8、7023 16 | 15、11、14、3、6、11、5、16 |

**没测出可靠的提升**：差别都在噪声范围内（两边各 80 个 session，差值的标准差约 8 个百分点）。
训练过程中的 rollout 看得出策略在动：5865 从更新前的 10/16 到 13–16/16，4986 稳在 14–15/16，
6159 从基线的 6/16 掉到 2–5/16，7365 在 2/16 和 11/16 之间跳。
5 道题、16 次更新，量太小，说明不了 GRPO 在这份数据上行不行；要看真实的效果，得准备全部 293 道题按默认配置跑。

### 3.3 第二次：8 道题、73 步

8 道 moto 题全部拿来训练（每道题被抽到 25–43 次），每步 4 道 × 16 个 session，`lr: 4e-5`，73 步。
只改了两个值：`save_every: 6`（一共 13 份、约 17 GB）和 `concurrency: 32`（见根目录 README 的"并发"）。
一步中位数 16.5 分钟（5–28 分钟），73 步的用时加起来 19.3 小时；越到后面越快，每 13 步一段的中位数从 20 分钟
降到最后 8 步的 6.5 分钟。68 步有更新；第 58、67、68、70、72 步的 64 个 session 全对，没有梯度。

训练过程中的 rollout，每 13 步一段：通过率 64% → 77% → 88% → 93% → 97% → 98%（最后一段是 8 步），
没正常收尾的 session（几乎都是撞 50 轮上限）从每步 40 个降到 3 个。

这 8 道题都训练过，上面的数字只说明记没记住见过的题。泛化用 15 道留出题量（§1.1）：
基座和第 72 步的权重各跑 240 个 session（每道 16 个），两个评测同时跑。

| | avg@16 | pass@16 |
|---|---|---|
| 基座 | 13.8%（33/240） | 40.0%（6/15） |
| 训练 73 步之后 | 27.5%（66/240） | 53.3%（8/15） |

| 留出题（过/16） | 基座 | 训练之后 |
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

**留出题上涨了，幅度别看得太准。** 7 道升、8 道平、没有降；把题重采样，avg@16 之差的 95% 区间是 +3 到 +27 个百分点。
涨幅集中在 4 道题上：pydicom-1256 +12、marshmallow-1343 +11、pydicom-1694 +4、marshmallow-1359 +2，多出来的 33 个里占 29 个；
sqlfluff 除 2419 外的 4 道、astroid 的 1866 和 1978、pydicom-901 两边都是 0。只有 15 道题、每边只跑了一遍。
撞 50 轮上限的 session 从 65% 降到 46%，两边都没有超时和崩溃。
8 道训练题自己：avg@8 从 62.5%（40/64）到 96.9%（62/64，只跑了一遍），pass@8 两边都是 8/8。
