# Rondo-RL

A rondo for agent RL — PyTRIO trains real harnesses, and the theme returns with every rollout.

用 PyTRIO 训练真实的 agent harness（Claude Code、Codex、pi、OpenCode、DeepSeek Harness）。每一步让 harness 在容器里
做题，按结果给 reward，
用组内相对的 advantage 更新一轮，再把新权重交回给 harness——同一批题带着新策略回归，所以叫 rondo。

这是个学习型的项目：clone 下来照着本文跑。不做包，不写防御性代码；采样、训练、存档全部走 [PyTRIO](https://docs.pytrio.com)
SDK，本地只准备数据、控制循环。

## 怎么运转的

```
              rondo.train：宿主机上的一个进程
┌─────────────────────────────────────────────────────────────────────────┐
│ pytrio_shim（FastAPI，:9000）                                            │
│   POST /v1/messages          ← Claude Code ┐                             │
│   POST /v1/responses         ← Codex       │ 请求 → prompt 的 token ids  │
│   POST /v1/chat/completions  ← pi、OpenCode│ → PyTRIO 采样 → 响应       │
│                                     ← dsh  ┘                             │
│                                                                         │
│ 主循环，每一步：                                                          │
│   ① 同步权重  save_weights_and_get_sampling_client_async()              │
│   ② rollout  开 N 个容器，跑 harness，评分                                │
│   ③ 轨迹     多轮请求 → 训练序列；reward → advantage                      │
│   ④ 更新     forward_backward_async → optim_step_async                   │
│   ⑤ 存档、记录  save_state / save_weights_for_sampler，swanlab.log        │
└─────────────────────────────────────────────────────────────────────────┘
     │ docker run / exec / rm                      │ PyTRIO SDK
     ▼                                             ▼
 任务镜像里的 harness                        PyTRIO 服务（采样、训练、存档）
```

- **harness 不知道背后是谁。** 它照常调用自己熟悉的 API，只是地址指到了 shim；shim 用 PyTRIO 上的
  `Qwen/Qwen3.5-4B:peft:256k` 采样。请求里的模型名只是个标签，API key 就是 session id。
- **三个前端，一条后端。** `anthropic.py`、`responses.py`、`chat.py` 各把一种 API 的请求翻译成
  "对话 + 工具"，之后的路完全相同：chat template 渲染成 token ids → 采样 → 解析出工具调用 → 按各自的 API 回响应。
- **token 级对齐。** prompt 用 chat template 渲染成文本、分词成 token ids 直接交给 sampler。harness 原样回放历史时，
  下一轮 prompt 的前半段直接沿用上一轮采样时的 token——模型怎么分的词就怎么留着，不重新分词——只给新长出来的
  部分（工具结果、这一轮的生成提示）分词。所以下一轮的 prompt 正好接着"上一轮的 prompt + 回复"，
  一个 session 的多轮请求能接成一条训练序列，只有模型自己生成的 token 算 loss。
- **reward 定义在任务里**，0 或 1：跑一条命令看退出码，或者把 agent 的 patch 带到干净容器里跑测试脚本。
- **本地不做梯度计算。** 前向、反向、优化器更新都在 PyTRIO 远端，走的是它的异步 API。

## 准备

需要 Linux、[uv](https://docs.astral.sh/uv/)、Docker（当前用户能直接跑 `docker ps`）、Node 22 和 npm（只在下载 harness 时用）。

```bash
git clone -b dev https://github.com/KMnO4-zx/Rondo-RL.git && cd Rondo-RL
uv sync                                   # Python 3.13 和依赖
uv run pytest                             # 离线单测：假的 docker、harness、PyTRIO，不需要 Docker 和登录
uv run trio login                         # PyTRIO：没有有效登录时会提示输入 API key
uv run swanlab login                      # SwanLab；swanlab.mode 不是 online 的话不用
PYTHONPATH=src uv run python -m rondo.harness   # 下载两份 Node、五个 harness 和 ripgrep 到 harnesses/，约 3.2 GB
```

- 当前用户用不了 Docker：`sudo usermod -aG docker $USER`，然后重新登录。
- 这个项目不是包，所以命令都带着 `PYTHONPATH=src`（`uv run pytest` 例外，路径配在 `pyproject.toml` 里）。
- `uv run pytest` 第一次会从 ModelScope 下载 Qwen3.5-4B 的 tokenizer（约 20 MB），之后走本地缓存。
- 下载 harness 要在 linux-x64 + glibc 的机器上做：npm 按当前系统挑平台包。`harnesses/` 里只有
  `package.json` 和 `package-lock.json` 进 git；本体约 3.2 GB，留在本地，运行时只读挂进每个容器。
- DeepSeek Harness 要求 Node ≥ 24.9，所以另有一份 Node 24（`harnesses/node24/`），只有它用；Claude Code、Codex、pi 仍在
  Node 22 上。在 Node 22 的宿主机上跑 `npm ci`，npm 会为它报一句 `EBADENGINE`，只是警告。
- Claude Code 是专有软件，自己下载并遵守它的条款。

想先确认 harness 能用：

```bash
docker run --rm -v "$PWD/harnesses:/opt/rondo:ro" python:3.12-slim \
    bash -c 'export PATH=/opt/rondo/node/bin:/opt/rondo/node_modules/.bin:$PATH; claude --version; codex --version; pi --version; opencode --version; /opt/rondo/ripgrep/rg --version | head -1; PATH=/opt/rondo/node24/bin:$PATH dsh --version'
```

## 跑一个例子

一个例子一个目录，里面有 `README.md`、`config.yaml`、`tasks.py`。下面的命令都在仓库根目录执行。

| 例子 | 做什么 |
|---|---|
| [`examples/smoke`](examples/smoke) | 让 harness 在容器里新建一个文件。用它确认整条路是通的 |
| [`examples/swegym_grpo`](examples/swegym_grpo) | 在 SWE-Gym 的 293 道 bug 修复题上做 GRPO。整个项目的端到端验收 |

```bash
# 只 rollout、不训练：用基座模型跑一轮，看轨迹
PYTHONPATH=src uv run python -m rondo.rollout examples/smoke/config.yaml --sessions 1

# 训练
PYTHONPATH=src uv run python -m rondo.train examples/smoke/config.yaml
```

## 目录

```
Rondo-RL/
├── src/
│   ├── pytrio_shim/       把 PyTRIO 上的模型变成三种 API 的端点
│   │   ├── shim.py          路由、按 session 记录、合成流式
│   │   ├── template.py      对话 → prompt 的 token ids；模型输出 → 工具调用
│   │   ├── anthropic.py     Anthropic Messages（Claude Code）
│   │   ├── responses.py     OpenAI Responses（Codex）
│   │   ├── chat.py          OpenAI Chat Completions（pi、OpenCode、dsh）
│   │   └── __main__.py      单独运行：python -m pytrio_shim [端口]
│   └── rondo/             agent RL 的训练循环
│       ├── train.py         主循环、存档与续训、进度条、SwanLab
│       ├── rollout.py       并发跑一组 session
│       ├── trajectory.py    多轮请求 → 训练序列；reward → advantage
│       ├── eval.py          reward：跑命令，或者取 patch 到干净容器里评分
│       ├── box.py           容器的开、执行、关
│       ├── harness.py       五个 harness 的配方；python -m rondo.harness 下载本体、两份 Node 和 ripgrep
│       └── config.py        TrainConfig：读 config.yaml 和任务
├── harnesses/            harness 的版本 pin（进 git）、本体、两份 Node 和 ripgrep（不进 git）
├── examples/             一个例子一个目录
├── runs/                 运行产物，不进 git
└── tests/                离线单测
```

建议从 `rondo/train.py` 的 `loop()` 读起，它是整个项目的目录：五步各调一个函数，顺着读下去就行。

## 配置

一份 `config.yaml` 就是一次实验的全部参数；路径都相对它所在的目录。每个键都是必填的，多了少了都直接报错。

| 键 | 含义 |
|---|---|
| `harness` | `claude_code` / `codex` / `pi` / `opencode` / `dsh` |
| `tasks` | 例子目录里的一个 `.py`，它导出一个 `tasks` 列表 |
| `steps` | 训练多少步 |
| `tasks_per_step` | 每步随机抽几道题 |
| `sessions_per_task` | 每道题几个 session，也就是 GRPO 的组大小 |
| `concurrency` | 同时最多跑几个 session |
| `max_turns` | 每个 session 最多请求模型这么多次，到了 shim 就拒绝服务 |
| `max_tokens` | 每次回复最多生成多少 token |
| `temperature`、`top_p` | 采样参数 |
| `timeout` | 一个 session 最多跑多少秒，到了就杀掉；超时的 session 不评分，reward 记 0 |
| `eval_timeout` | 评分最多跑多少秒 |
| `lr` | 学习率 |
| `save_every` | 每隔多少 step 存一次档；最后一步一定存，0 表示只在最后一步存 |
| `resume` | 上次的 `runs/<时间>` 目录：从这里接着训；新训填 `null` |
| `swanlab` | 原样展开成 `swanlab.init` 的关键字参数：`project`、`name`（实验名）、`mode`、`workspace`、`tags`…… |

训练用的模型固定为 `Qwen/Qwen3.5-4B:peft:256k`，写在 `rondo/config.py` 的 `MODEL` 里。

## 训练时看什么

终端上是两层进度条（外层按 step，内层按当前这一步的 session），每步结束打一行摘要：

```
step 11: reward 0.906, failed 24/32, samples 34, breaks 2, outside vocab 0, loss -0.0109, 829s
train:  75%|███████▌  | 12/16 [1:47:53<53:51, 807.79s/it, loss=-0.0109, reward=0.906]
  rollout step 12:  50%|█████▌     | 16/32 [03:20<03:20, 12.50s/it, failed=10, reward=0.438]
```

完整的指标每个 step 一行记到 SwanLab（实验的 config 就是这份 `config.yaml`）：

| 键 | 含义 |
|---|---|
| `rollout/sessions`、`rollout/failed` | 这一步的 session 数；其中 harness 没有正常收尾的（超时，或者撞上 `max_turns`、崩溃而退出） |
| `rollout/reward_mean`、`rollout/reward_std` | reward 的均值和标准差 |
| `rollout/zero_variance_groups` | reward 全相同的组占多少。这些组没有梯度 |
| `rollout/eval_seconds` | 平均每个 session 评分用了多久 |
| `trajectory/requests_per_session` | 平均每个 session 请求模型几次 |
| `trajectory/continuation_rate` | "上一轮的 prompt + 回复原样留在下一轮的 prompt 里"的衔接处占多少 |
| `trajectory/chains`、`trajectory/breaks` | 这一步所有 session 的请求一共接成了几条序列；断了几处 |
| `trajectory/outside_vocab` | 带着词表以外 token、没法送去训练的序列有几条（见"已知限制"） |
| `trajectory/trainable_tokens` | 带梯度的 response token 总数 |
| `train/samples` | 送去训练的序列数 |
| `train/loss_sum`、`train/loss_mean`、`train/token_count`、`opt/*` | PyTRIO 返回的指标：`token_count` 是这一批序列的总位置数（prompt 也算在内），`loss_mean = loss_sum / token_count`；`opt/*` 的键名由服务端定 |
| `time/sync`、`time/rollout`、`time/update`、`time/save`、`time/step` | 每一步各个阶段用了多少秒 |

这一步没有可训练的样本（各组的 reward 都相同）时不更新，也就没有 `train/loss*` 和 `opt/*`，摘要里写着 `no update`。

reward 评的是 session 留下的改动，不是 harness 有没有体面地收尾：撞上 `max_turns`、中途崩溃的 session 照样评分。
只有超时的不评（那时 harness 还在容器里改文件），reward 记 0。

## 存档和续训

PyTRIO 的三种保存各管各的用途：

| 调用 | 存什么 | 之后能做什么 |
|---|---|---|
| `save_state(name)` | 权重 + 优化器状态 | 续训 |
| `save_weights_for_sampler(name)` | 只有权重 | `rondo.rollout --checkpoint <URI>` 加载后采样 |
| `save_weights_and_get_sampling_client()` | 临时权重，6 小时后自动删除 | 每一步让 shim 用上最新权重；不能当存档 |

- 按 `save_every` 存档时两种都存：`rondo-step-<步数>-state` 和 `rondo-step-<步数>-sampler`，默认永不过期。
  state 带着优化器状态，比 weights 占地方；step 多了就调大 `save_every`。
- 每存一次，往 `runs/<时间>/checkpoints.jsonl` 加一行：`{"step", "weights", "state", "swanlab_id"}`。
- **续训**：把 `resume` 填成上次的 `runs/<时间>` 目录。训练从最后一行的下一步接着跑，产物继续写进那个目录，
  SwanLab 也接着同一个实验记。任务怎么抽、模型怎么采样都不恢复，所以续上的结果和"不中断一直跑"不会逐 token 相同。
- **评测**：想知道练得怎么样，就拿某一步的 `weights`，在和基线同样的条件下再 rollout 一遍，和训练前比：

  ```bash
  PYTHONPATH=src uv run python -m rondo.rollout <评测用的 config.yaml> --checkpoint <weights URI>
  ```

  `rondo.rollout` 每跑一次随机抽 `tasks_per_step` 道题、每道题跑 `sessions_per_task` 个 session，评测用的配置里
  把这两个数按要考的范围填（全考就把 `tasks_per_step` 设成题目总数）。每道题的 session 别太少，十几二十个才看得出
  通过率的变化。考几道训练时没抽到的题，才分得出是学会了做题，还是只记住了见过的题。
  两个评测想同时跑（比如基座和训练后的权重各一份），给它们各一个端口：`--port 9000`、`--port 9001`。
  报结果时报两个数：**avg@k** 是每道题 k 个 session 的平均通过率；**pass@k** 是 k 个里至少一个通过就算这道题过了。
  两个都写成百分比，括号里带分子/分母。
- **Ctrl+C**：实验在 SwanLab 上标成 aborted，容器都关掉，进程以退出码 130 结束。之后把 `resume` 填成终端里
  打出来的那个 `runs/<时间>` 目录，就从最近一次存档接着训。

## 任务怎么定义

任务是普通的 dict，写在例子的 `tasks.py` 里。核心代码只认这几个键：`id`、`instruction`、`image`、`repo`、
`setup`、`test`。`test` 有两种，`rondo/eval.py` 各管一种：

```python
# ① 跑一条命令：harness 跑完后在它自己的容器里、repo 目录下执行，退出码 0 → reward 1
{"id": "hello",
 "instruction": "在仓库里新建 hello.txt，写入一行 hello。",
 "image": "python:3.12-slim",
 "repo": "/work",                    # harness 的工作目录
 "setup": "mkdir -p /work",          # harness 启动前执行的命令
 "test": {"command": "test \"$(cat hello.txt)\" = hello"}}

# ② 评分脚本：取出 agent 的 patch，带到同一个镜像的干净容器里打上、跑脚本、读测试结果
{"id": "getmoto__moto-7365",
 "instruction": "<issue 的原文>",
 "image": "xingyaoww/sweb.eval.x86_64.getmoto_s_moto-7365:latest",
 "repo": "/testbed",                 # 必须是 git 仓库，patch 从这里取
 "setup": "export PATH=/opt/miniconda3/envs/testbed/bin:$PATH",
 "test": {"script": "<评分脚本>",
          "fail_to_pass": [...],    # 这些测试必须通过
          "pass_to_pass": [...]}}   # 这些测试也不能挂
```

② 的判分：列出的测试在输出里都是 `PASSED` 或 `XFAIL` 才算过；失败、出错、没跑到都算不过。

**加一个例子**：

1. 新建 `examples/<名字>/`，放 `README.md`、`config.yaml`（从 `smoke` 复制一份改）、`tasks.py`。
2. 需要下载数据、生成任务的，照 `examples/swegym_grpo/prepare.py` 写一个 `prepare.py`。重的依赖用
   `uv run --with <包> python examples/<名字>/prepare.py` 临时装，不进 `pyproject.toml`。
3. 任务是它"有时能做对"的：一组 session 的 reward 全相同时，这道题这一步没有梯度。

## 换一个 harness 的版本

harness 的版本一变，系统提示和工具定义就变，所以必须显式 pin：`harnesses/package.json` 和
`package-lock.json` 都进 git。升级分三步：

```bash
# 1. 改 harnesses/package.json 里的版本号
# 2. 更新锁文件（只改锁文件，不下载、不执行包里的脚本）
npm install --prefix harnesses --package-lock-only --ignore-scripts
# 3. 重新下载本体
PYTHONPATH=src uv run python -m rondo.harness
```

新版本的命令行参数可能有变化，对照 `rondo/harness.py` 里的配方改，再用 `examples/smoke` 跑一遍。
OpenCode 另有一处要注意：npm 上的 `latest`（1.19.6）是 V1，官网文档写的是 V2，两者的配置格式不同；
V1 的文档看 GitHub 上对应版本的 tag。DeepSeek Harness 的文档和配置目录跟着包走：装好的
`harnesses/node_modules/@deepseek-ai/dsh/docs/` 就是 pin 的那个版本的；`dsh --profile headless --dump-config` 打印
叠完 `$DSH_HOME/cordis.patch.yml` 之后的配置树（命令行参数那一层不在里面）。

## 单独试用 shim

```bash
PYTHONPATH=src uv run python -m pytrio_shim 9000
```

用基座模型采样，不训练，也不挑 session。把手头任何一个能自定义 API 地址的 agent 指过来就能试：
Anthropic 风格的填 `http://<这台机器>:9000`，OpenAI 风格的填 `http://<这台机器>:9000/v1`，API key 随便填。
每次请求结束，终端会打出 prompt 和回复的 token 数、工具调用数、耗时和回复的原文。

## 已知限制

- **安全**：容器里执行的是模型生成的命令，SWE-Gym 的镜像里还是 root，而且默认能访问宿主机和外网。
  不要在存着敏感服务的机器上跑。
- **4B 的模型在真实 harness 里能干活，但常常收不了尾。** 2026-11-27 在 SWE-Gym 的 8 道 moto 题上，基座模型只
  rollout（每题 2 个 session）：Codex 做对 10/16，Claude Code 13/16，pi 10/16，OpenCode 10/16，DeepSeek Harness
  11/16（后两个是 2026-11-30 加的）；Codex 每题 16 个 session 的两轮是
  77/128。但一轮里七成以上的 session 会撞上 `max_turns`（改对了还在反复试，其中一半多的改动是对的），偶尔调用
  harness 没声明的工具，或者吐出一个没闭合的工具调用，harness 就把它当成最终回答、当场结束。
  训练前先只 rollout 看通过率：一组 session 的 reward 全相同时，这道题这一步没有梯度。
- **学习率要按 LoRA 来定。** 这里是 LoRA（rank 32）+ Adam。toy 任务上实测：`1e-4` 三次更新，做对的比例就从 0 到 1；
  `4e-5` 五次；`1e-5` 十次才到 0.5。`1e-6` 这种全参数训练用的值，几十步内看不出变化。两个例子的 `lr` 都填的 `4e-5`。
- **训练效果：留出题上涨了，但只在 8 道题、15 道留出题的规模上量过一次。** 在 8 道 moto 题上训 73 步（68 次更新），
  15 道 SWE-bench 的留出题各 16 个 session：avg@16 从 13.8% 到 27.5%（33/240 → 66/240），pass@16 从 40.0% 到 53.3%
  （6/15 → 8/15）；
  7 道升、8 道平、没有降，涨幅集中在 4 道题上。更早的一次（5 道训练、3 道留出，16 次更新）没测出差别：训练过的题
  45/80 → 49/80，留出的 32/48 → 33/48。全部 293 道题按默认配置的训练还没跑过，数字和条件见
  [`examples/swegym_grpo`](examples/swegym_grpo)。
- **harness 改写历史会断链。** 压缩或截断上下文、回放时改写内容、系统提示中途变化（比如自动加载了
  `CLAUDE.md`）、旁路请求（子代理、标题生成）都会让下一轮的 prompt 不再接在上一轮后面。
  这时轨迹在断的地方拆成两条序列：不影响正确性，只是拆出来的后一条开头少了上下文。
  看 `trajectory/breaks` 就知道断了多少次。四个 harness 在 50 轮以内都没有改写历史（prompt 最长到 56 208 个 token；
  OpenCode 是 2026-11-30 实测的：16 个 session、564 次请求，一处没断），所以基座模型下它是 0
  （64 个 session、2862 次请求，一处没断）。DeepSeek Harness 例外，断了 1 处（同一天实测：16 个 session、663 次请求）：
  模型连着几次发出一模一样的工具调用时，它往对话里插一条提醒的 user 消息；Qwen3.5 的 chat template 只给最后一条 user
  消息之后的 assistant 消息留 `<think>` 空块，前面几轮被重新渲染，token 前缀就变了。这是它自带的防打转机制，配方里留着。
  训练之后见过另一种断法：模型在工具调用后面又写了字（万分之几的回复，都是多出来的 `<|im_start|>`），
  而 shim 回给 harness 的永远是先文字后调用，顺序对不上。断开之后的下一轮会重新接上。
- **采样器偶尔会采到词表以外的 token。** 模型的输出层比 tokenizer 的词表长（Qwen3.5-4B：248 320 对 248 077），
  多出来的位置从没用过，但采到的概率不是 0：73 步的训练里遇到过一次，那次更新被 PyTRIO 的客户端整个拒收。
  这种 token 没有文字，harness 看不到它，可回放采样时的 token 时它会留在之后每一轮的 prompt 里。所以带着它的
  那条链不训练，`trajectory/outside_vocab` 记着这样的链有几条。`SamplingParams` 没有屏蔽 token 的选项，
  只能在拼训练数据时跳过。
- **并发。** 同时最多跑 `concurrency` 个 session，PyTRIO 的在途请求上限也跟着它设（SDK 默认 16）。
  2026-11-29 实测 32 也行：64 个 session 的 rollout 从 9 分钟上下降到 5.6 分钟，单个请求从约 105 token/s 降到约 64，
  结果和并发 16 时没有差别。另外，用训练端同步过来的权重采样比基座慢三成左右（单个请求：并发 16 时约 60–65 token/s，
  基座约 95；并发 32 时约 45 对 64），训练时的 rollout 比只 rollout 的时候久。
- **长度上限。** PyTRIO 对单条训练序列有上限（`get_server_capabilities()` 里的 `max_seq_len`、`max_tokens_per_request`），
  超了这一步会报 `ValidationError`。Rondo 不会自动把过长的序列切块。`Qwen/Qwen3.5-4B:peft:256k` 的训练端
  `max_seq_len` 是 262144，和上下文一样长，所以采样得出的序列训练端都收得下；换模型时先看一眼这两个值。
- **shim 只支持文字和 function 工具。** 图片、server tool、reasoning 都不支持；harness 回传的 reasoning 一律丢弃。
  模型硬要调一个 harness 没声明的工具时（Qwen3.5-4B 在 Codex 下常调 `apply_patch`），harness 拿到的是一个它不认识的
  调用：Codex 会把报错回给模型，多数时候模型换个办法接着做。反过来的情况也有：DeepSeek Harness 的 `bash` 工具把
  `description` 列为必填，基座模型常常漏写：24 个 moto session 里 726 次 bash 调用有 60 次被它以 `INVALID_ARGS` 拒掉。
- **harness 的配方都在 SWE-Gym 的 moto 镜像里实测过**（前三个 2026-11-27，OpenCode、DeepSeek Harness 2026-11-30）。
  它们的版本、离线开关、启动参数都在 `rondo/harness.py` 的五张表里。某个 harness 接不上时，先看 `runs/<时间>/` 里它的 `*.request.json` 和
  `*.harness.err`。
- **没正常收尾的 session。** 撞上 `max_turns`、崩溃的 session 照样评分，评的是它留下的改动；超时的不评，reward 记 0。
  这几种都计入 `rollout/failed`，原因写在每个 session 的 `*.result.json` 里（`timeout` / `turn limit` / 退出码）。
- **残留容器。** 进程被 `kill -9` 或者崩溃时来不及关容器。容器名都以 `rondo-` 开头，一条命令清掉：
  `docker rm -f $(docker ps -aq --filter name=rondo-)`。
- **SwanLab 的 `local` 模式**（本地看板）要另外装看板：`uv add 'swanlab[dashboard]'`。不想联网时用 `offline`
  （先存本地，以后 `swanlab sync` 上传）或 `disabled` 就够了。
- **镜像占的是 Docker 的数据盘。** 默认在系统盘的 `/var/lib/docker`，先看一眼放不放得下：
  `docker info -f '{{.DockerRootDir}}'`。本地已有的镜像不会再拉，所以训练的每一步都不碰 Docker Hub。

## 代码约定

采样和训练只通过 PyTRIO SDK。不写 try/except 兜底，不写重复 SDK 校验的 assert，不做重试，出错就让 traceback
冒出来；唯一的"防御"是 session 超时——卡死的 agent 必须被杀掉。任务和 harness 都是普通的 dict 和函数。
改代码时照这个来。
