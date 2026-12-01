"""假的 docker（离线测试用）：容器是一个目录，exec 是把脚本里的路径换进这个目录，然后在本机真的跑一遍。

行为由环境变量告诉它（见 conftest.py 的 fake_docker fixture）：
    FAKE_DOCKER_ROOT      容器都建在这个目录下，一个容器一个子目录
    FAKE_DOCKER_LOG       每次调用记一行 JSON（收到的参数）
    FAKE_DOCKER_BIN       exec 时加到 PATH 最前面的目录，里面放假的 harness
    FAKE_DOCKER_REPO      任务里的 repo 路径：脚本里的 <repo> 换成 <容器>/fs<repo>
    FAKE_DOCKER_TEMPLATE  docker run 时把它整个拷进新容器，当作镜像里的内容
    FAKE_DOCKER_FAIL_RUN  设了的话 docker run 一律失败
    FAKE_DOCKER_RUN_DELAY docker run 先等这么多秒再建容器
"""

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

IMAGES = Path(os.environ["FAKE_DOCKER_ROOT"]).parent / "images"


def start(args: list[str]) -> int:
    if os.environ.get("FAKE_DOCKER_FAIL_RUN"):
        print("docker: Error response from daemon: pull access denied for img", file=sys.stderr)
        return 125
    sid = args[args.index("--name") + 1]
    time.sleep(float(os.environ.get("FAKE_DOCKER_RUN_DELAY", 0)))
    fs = Path(os.environ["FAKE_DOCKER_ROOT"]) / sid / "fs"
    if fs.exists():
        print(f'docker: Error response from daemon: The container name "/{sid}" is already in use', file=sys.stderr)
        return 125
    if template := os.environ.get("FAKE_DOCKER_TEMPLATE"):
        shutil.copytree(template, fs, symlinks=True)
    else:
        fs.mkdir(parents=True)
    print(sid)
    return 0


def execute(args: list[str]) -> int:
    sid, _, _, script = [a for a in args[1:] if a != "-i"]
    container = Path(os.environ["FAKE_DOCKER_ROOT"]) / sid
    if not (container / "fs").exists():
        print(f"docker: Error response from daemon: No such container: {sid}", file=sys.stderr)
        return 1
    (container / "home").mkdir(exist_ok=True)
    (container / "fs/tmp").mkdir(exist_ok=True)
    script = (
        script.replace(f"/home/rondo/{sid}", f"{container}/home")  # session 私有目录
        .replace("/tmp/", f"{container}/fs/tmp/")  # 容器里的 /tmp
        .replace(os.environ["FAKE_DOCKER_REPO"], f"{container}/fs{os.environ['FAKE_DOCKER_REPO']}")  # 工作目录
    )
    env = os.environ | {
        "PATH": f"{os.environ['FAKE_DOCKER_BIN']}:{os.environ['PATH']}",
        "FAKE_SID": sid,
        "FAKE_FS": str(container / "fs"),
    }
    child = subprocess.Popen(
        ["bash", "-c", script],
        cwd="/",
        env=env,
        start_new_session=True,  # 自己一个进程组：rm -f 才能连它一起杀掉
        stdin=sys.stdin.buffer if "-i" in args else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    (container / "pid").write_text(str(child.pid))

    # 输出由这里中转：这个进程被杀掉时，调用方那头的管道才能读到 EOF（和真 docker exec 一样）
    def pump(source, target):
        while chunk := source.read1(65536):
            target.write(chunk)
            target.flush()

    for source, target in ((child.stdout, sys.stdout.buffer), (child.stderr, sys.stderr.buffer)):
        threading.Thread(target=pump, args=(source, target), daemon=True).start()
    return child.wait()


def pull(args: list[str]) -> int:
    with IMAGES.open("a") as f:  # 假的镜像库：拉过的镜像记一行
        f.write(args[-1] + "\n")
    return 0


def inspect(args: list[str]) -> int:
    return 0 if args[-1] in IMAGES.read_text().split() else 1  # 本地有没有这个镜像


def remove(args: list[str]) -> int:
    container = Path(os.environ["FAKE_DOCKER_ROOT"]) / args[-1]
    with contextlib.suppress(ProcessLookupError, FileNotFoundError):
        os.killpg(int((container / "pid").read_text()), signal.SIGKILL)
    shutil.rmtree(container, ignore_errors=True)
    return 0


if __name__ == "__main__":
    if path := os.environ.get("FAKE_DOCKER_LOG"):
        with open(path, "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\n")
    command = {"pull": pull, "image": inspect, "run": start, "exec": execute, "rm": remove}[sys.argv[1]]
    sys.exit(command(sys.argv[1:]))
