"""box.py：容器的开、执行、关。docker 是假的（tests/fake_docker.py）。"""

import json
import os
import subprocess

import pytest

from rondo import box

SID = "a1b2c3-0000-00-00"


def docker_calls(tmp_path) -> list[list[str]]:
    """假的 docker 到目前为止收到的每次调用。"""
    return [json.loads(line) for line in (tmp_path / "docker.log").read_text().splitlines()]


def test_start_mounts_harnesses_read_only_and_remove_deletes(fake_docker, tmp_path):
    box.start(SID, "python:3.12-slim")
    assert (fake_docker / SID / "fs").is_dir()
    [call] = docker_calls(tmp_path)
    assert call[:4] == ["run", "-d", "--name", SID]
    assert call[-3:] == ["python:3.12-slim", "sleep", "infinity"]
    assert "--add-host=host.docker.internal:host-gateway" in call
    assert f"{box.HARNESSES}:/opt/rondo:ro" in call  # harnesses/ 只读挂进 /opt/rondo

    box.remove(SID)
    assert not (fake_docker / SID).exists()
    box.remove("never-started")  # 容器本来就不在也算成功


def test_run_returns_exit_code_and_both_streams(fake_docker, tmp_path):
    box.start(SID, "img")
    assert box.run(SID, "echo out; echo err >&2; exit 3", timeout=10) == (3, "out\n", "err\n", False)
    assert box.run(SID, "cat", timeout=10, stdin="from stdin\n") == (0, "from stdin\n", "", False)
    assert [c for c in docker_calls(tmp_path) if c[0] == "exec"] == [
        ["exec", SID, "bash", "-c", "echo out; echo err >&2; exit 3"],
        ["exec", "-i", SID, "bash", "-c", "cat"],
    ]


def test_run_times_out_keeps_what_came_out_and_the_container_can_still_be_killed(fake_docker):
    box.start(SID, "img")
    assert box.run(SID, "echo partial; sleep 30", timeout=1) == (None, "partial\n", "", True)

    pid = int((fake_docker / SID / "pid").read_text())  # docker exec 断开了，容器里的进程还在跑
    assert os.kill(pid, 0) is None
    box.remove(SID)  # 关容器才把它清掉
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_run_in_a_missing_container_reports_dockers_error(fake_docker):
    error = "docker: Error response from daemon: No such container: nope\n"
    assert box.run("nope", "true", timeout=10) == (1, "", error, False)


def test_pulls_each_missing_image_once_and_leaves_local_ones_alone(fake_docker, tmp_path):
    box.pull(["b:latest", "a:latest", "a:latest"])
    assert docker_calls(tmp_path) == [
        ["image", "inspect", "a:latest"], ["pull", "a:latest"], ["image", "inspect", "b:latest"], ["pull", "b:latest"]
    ]
    box.pull(["a:latest"])
    assert docker_calls(tmp_path)[-1] == ["image", "inspect", "a:latest"]  # 本地有了：只查一下，不再拉


def test_start_failure_raises(fake_docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_RUN", "1")
    with pytest.raises(subprocess.CalledProcessError):
        box.start(SID, "missing:latest")
    assert not fake_docker.exists()
