"""一个 session 一个容器：开、执行、关。docker 命令只在这个文件里出现。"""

import subprocess

from rondo.harness import HARNESSES, MOUNT


def start(sid: str, image: str, mounts=()) -> None:
    """起一个常驻容器。harnesses/ 只读挂在 /opt/rondo，host.docker.internal 指向宿主机上的 shim。"""
    extra = [item for source, target in mounts for item in ("-v", f"{source}:{target}:ro")]
    subprocess.run(
        [
            "docker", "run", "-d", "--name", sid,
            "--add-host=host.docker.internal:host-gateway",
            "-v", f"{HARNESSES}:{MOUNT}:ro",
            *extra,
            image, "sleep", "infinity",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def run(sid: str, script: str, timeout: float | None, stdin: str = "") -> tuple[int | None, str, str, bool]:
    """在容器里跑一段 bash。返回 (退出码, stdout, stderr, 是否超时)；超时的话退出码是 None。"""
    args = ["docker", "exec", *(["-i"] if stdin else []), sid, "bash", "-c", script]
    process = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace",
    )
    try:
        out, err = process.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()  # 只断开了 docker exec；容器里的进程等 remove() 连容器一起清掉
        out, err = process.communicate()
        return None, out, err, True
    return process.returncode, out, err, False


def remove(sid: str) -> None:
    """删掉容器（连同里面还在跑的进程）。跑完、超时、出错都走到这里；容器本来就不在也算成功。"""
    subprocess.run(["docker", "rm", "-f", sid], capture_output=True)


def pull(images) -> None:
    """开容器之前把镜像拉好：拉镜像的时间不算进 session 的超时。本地已有的不拉——训练每一步都走到这里，
    不该每一步都去问 Docker Hub（未登录的用户每小时只有 100 次拉取额度，还是整台机器共用的）。"""
    for image in sorted(set(images)):
        local = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
        if local.returncode:  # 本地没有
            subprocess.run(["docker", "pull", image], check=True)
