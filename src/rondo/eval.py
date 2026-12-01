"""reward 在这里算：按任务里 test 的写法评分，通过得 1，否则 0。

    test = {"command": "<shell 命令>"}
        ① harness 跑完后，在 session 自己的容器里执行它，退出码 0 → reward 1

    test = {"script": "<评分脚本>", "fail_to_pass": [...], "pass_to_pass": [...]}
        ② 从 session 容器里取出 agent 的 patch → 带到一个干净容器里打上 → 跑评分脚本 →
          读输出里的 PASSED / FAILED / ERROR / XFAIL 行判分。SWE-bench 这一类的任务用它

② 另开干净容器，是因为 agent 可能改过测试文件或环境，在它自己的容器里跑测试不可信。
"""

import re
import shlex

from rondo import box

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # 评分输出里可能带颜色码
# pytest -rA 的汇总行：<状态> <测试 id>[ - 说明]。测试 id 里可能有空格（参数化的用例），说明里可能有任何东西
LINE = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL)\s+(?:\[.*?\]\s*)?(.+?)(?:\s+-\s.*)?$", re.M)
HARNESS_DIRS = ".claude .codex .pi"  # harness 自己建的目录，不算 agent 的改动（OpenCode、DeepSeek Harness 的文件都在 $HOME 下，不在仓库里）
EVAL_SCRIPT = "/tmp/rondo-eval.sh"


def matches(path: str, name: str) -> bool:
    """汇总行里的测试路径是不是列出来的那个测试。名字前面可以带目录（../../testbed/tests/…）。"""
    if path == name or path.endswith(f"/{name}"):
        return True
    # 参数化的用例 id 里有空格时，数据集里的名字在第一个空格处被截断了（test_x[(a, b)] 只留下 test_x[(a,）：按前缀对。
    # 完整 id 在截断处必须正好是空格，不然 test_x[a 会冒充 test_x[ab]。截断后的名字可能正好以 ] 收尾，看不出是截断的
    # （SWE-bench validation 的 sqlfluff-1517：bits[OFFSET(0)] + 7 只留下 bits[OFFSET(0)]），所以是不是截断只看这个空格
    if "[" not in name:
        return False
    start = path.find(name)
    return start >= 0 and (start == 0 or path[start - 1] == "/") and path[start + len(name) :].startswith(" ")


def grade(output: str, test: dict) -> bool:
    """列出的测试（FAIL_TO_PASS、PASS_TO_PASS）都跑到了，而且都是 PASSED 或 XFAIL。
    比官方判分严：官方把输出里没有的测试当作通过，这里当作没跑到、不通过。"""
    ran = {path.lstrip("./"): status for status, path in LINE.findall(ANSI.sub("", output))}
    listed = test["fail_to_pass"] + test["pass_to_pass"]
    return all(
        states and set(states) <= {"PASSED", "XFAIL"}
        for states in ([status for path, status in ran.items() if matches(path, name)] for name in listed)
    )


def score(sid: str, task: dict, eval_timeout: int, out_dir) -> float:
    """session 正常结束之后算 reward。patch 和测试输出留在 out_dir 里。"""
    test, repo = task["test"], shlex.quote(task["repo"])
    if "command" in test:
        code, out, err, _ = box.run(sid, f"cd {repo} && {test['command']}", eval_timeout)
        (out_dir / f"{sid}.test.txt").write_text(out + err)
        return float(code == 0)

    patch = box.run(
        sid,
        f"cd {repo} && git clean -fdxq -- {HARNESS_DIRS} && git add -A && git diff --cached --binary",
        timeout=None,
    )[1]
    (out_dir / f"{sid}.patch.diff").write_text(patch)
    if not patch.strip():
        return 0.0

    esid = f"{sid}-eval"
    box.start(esid, task["image"])
    try:
        applied = box.run(esid, f"cd {repo} && git apply -v -", timeout=None, stdin=patch)
        if applied[0]:
            (out_dir / f"{sid}.test.txt").write_text(applied[1] + applied[2])
            return 0.0
        _, out, err, _ = box.run(
            esid, f"cat > {EVAL_SCRIPT} && cd {repo} && bash {EVAL_SCRIPT}", eval_timeout, stdin=test["script"]
        )
        (out_dir / f"{sid}.test.txt").write_text(out + err)
        return float(grade(out + err, test))
    finally:
        box.remove(esid)
