# smoke：冒烟测试

让 harness 在容器里完成一件小事——在仓库里新建 `hello.txt`，写入一行 `hello`。只看流程通不通，不看模型学没学会。

跑通它意味着整条路是通的：harness 在容器里启动、所有模型请求都落在 shim 上、shim 返回的工具调用被 harness
执行、改动被评分、容器被关掉、轨迹和 reward 留在了 `runs/` 里。

## 任务

`tasks.py` 里只有一个任务：

| 键 | 值 | 说明 |
|---|---|---|
| `image` | `python:3.12-slim` | 任务镜像 |
| `repo` | `/work` | harness 的工作目录 |
| `setup` | `mkdir -p /work` | harness 启动前在容器里执行的命令 |
| `test.command` | `test "$(cat hello.txt)" = hello` | harness 跑完后在 `repo` 下执行，退出码 0 → reward 1 |

## 跑

前提见仓库根目录的 README：登录 PyTRIO、Docker 可用、harness 已下载。下面的命令都在仓库根目录执行。

```bash
# 只 rollout、不训练：用基座模型跑一轮。先用 --sessions 1 跑通一个，再去掉它
PYTHONPATH=src uv run python -m rondo.rollout examples/smoke/config.yaml --sessions 1 --harness codex

# 训练 4 步（config.yaml 的 steps）：每步 1 道题 × 4 个 session
PYTHONPATH=src uv run python -m rondo.train examples/smoke/config.yaml
```

`rondo.rollout` 的四个选项都是可选的：

| 选项 | 含义 |
|---|---|
| `--harness claude_code\|codex\|kimi_code\|pi\|opencode\|dsh` | 换一个 harness，覆盖配置里的 `harness` |
| `--sessions N` | 每道题几个 session，覆盖配置里的 `sessions_per_task` |
| `--checkpoint <URI>` | 用某一步存档的权重采样。URI 在 `runs/<时间>/checkpoints.jsonl` 的 `weights` 里 |
| `--port <端口>` | shim 监听的端口，默认 9000。两个评测同时跑（比如基座模型和训练后的权重各一份）就各给一个端口 |

六个 harness 各跑一次，对比各自的 `*.request.json` 和 `*.trace.jsonl`，就能看到它们发给 shim 的请求有什么不同。

## 结果在哪

```
runs/20261127-153000/
├── step-0000/                    只 rollout 时只有这一个目录；训练时每步一个
│   ├── rondo-1a2b3c-0000-00-00.trace.jsonl     轨迹：每次请求一行（轮次、token 数、耗时、回复原文、工具调用）
│   ├── rondo-1a2b3c-0000-00-00.result.json     结果：任务、reward、失败原因、轮数、耗时
│   ├── rondo-1a2b3c-0000-00-00.request.json    最后一次请求的请求体，也就是 harness 发给 shim 的原文
│   ├── rondo-1a2b3c-0000-00-00.harness.jsonl   harness 的 stdout
│   ├── rondo-1a2b3c-0000-00-00.harness.err     harness 的 stderr（有内容才有这个文件）
│   └── rondo-1a2b3c-0000-00-00.test.txt        评分命令的输出
├── stats.json                    只 rollout 时有：这一轮的统计
└── checkpoints.jsonl             训练时才有：每存一次档加一行
```

容器名是 `rondo-<6 位标记>-<step>-<题的下标>-<session 的下标>`，文件名用它开头。

## 怎么算跑通了

- `stats.json` 里 `rollout/failed` 是 0：没有 session 超时、撞上轮数上限或者崩溃。
- `trajectory/breaks` 是 0、`trajectory/continuation_rate` 是 1：这个 harness 的多轮请求接成了一条链
  （下一轮的 prompt 原样带着上一轮的 prompt 和回复）。不是 0 也不影响正确性，见根目录 README 的"已知限制"。
- `*.trace.jsonl` 里能看到工具调用，下一轮的请求里带着工具的结果。
- `docker ps -a` 里没有 `rondo-` 开头的容器。

reward 是多少此时不重要。卡住了先看 `*.harness.err` 和 `*.request.json`。

进程被 `kill -9` 或者崩溃时容器会留下来，清掉：

```bash
docker rm -f $(docker ps -aq --filter name=rondo-)
```

## 训练时看什么

```
step 0: reward 0.25, failed 1/4, samples 4, breaks 0, outside vocab 0, loss 0.52, 200s
train:  25%|██▌        | 1/4 [03:20<10:00, loss=0.52, reward=0.25]
  rollout step 1:  50%|█████▌     | 2/4 [01:10<01:10, failed=0, reward=0.5]
```

每步结束打一行摘要；`no update` 表示这一步所有组的 reward 都相同（advantage 全为 0，没有东西可训练）。
完整的指标在 SwanLab，键的含义见根目录 README。

## 调参

改 `config.yaml`。每个键的含义见 `src/rondo/config.py`，这里最常动的几个：

| 键 | 说明 |
|---|---|
| `harness` | `claude_code` / `codex` / `kimi_code` / `pi` / `opencode` / `dsh` |
| `sessions_per_task` | 每道题几个 session，也就是 GRPO 的组大小。组里有人对有人错才有梯度 |
| `max_turns` | 每个 session 最多请求模型几次，到了 shim 就拒绝服务（HTTP 400），harness 随即结束 |
| `max_tokens` | 每次回复最多生成多少 token |
| `timeout` | 一个 session 最多跑多少秒，到了就杀掉，reward 记 0 |
| `steps`、`lr`、`save_every` | 训练步数、学习率、每隔几步存一次档 |

**续训**：把 `resume` 填成上次的 `runs/<时间>` 目录再跑一次，就从最近一次存档的下一步接着跑，
产物继续写进那个目录，SwanLab 也接着同一个实验记。
