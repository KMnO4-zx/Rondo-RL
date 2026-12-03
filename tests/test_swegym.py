"""swegym_grpo 例子（离线）：prepare.py 把一道题变成任务、拿标准答案验证评分流程、写 tasks.jsonl。
官方 harness（swegym）和数据集都不装：这里给 prepare.py 一个假的 TestSpec，任务镜像用一个模板目录代替。"""

import json
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rondo import config
from test_box import docker_calls

EXAMPLE = Path(__file__).parents[1] / "examples" / "swegym_grpo"
prepare = runpy.run_path(str(EXAMPLE / "prepare.py"))  # 例子里没有包，直接按路径加载
ID = "Project-MONAI__MONAI-1"
APP = "def double(x):\n    return 1\n\n\ndef identity(x):\n    return x\n"
TESTS = '''import app


def test_identity():
    assert app.identity(2) == 2


if __name__ == "__main__":  # 代替 pytest -rA：每个测试打一行汇总
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"PASSED tests/test_app.py::{name}")
            except AssertionError:
                print(f"FAILED tests/test_app.py::{name} - AssertionError"
                )
'''


def git(repo, *args) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def gold(fake_docker, tmp_path, monkeypatch) -> dict:
    """任务镜像 = 一个 /testbed 仓库：app.py 的 double() 有 bug，测试只覆盖了 identity()。
    标准答案和测试补丁都用真的 git diff 生成，和数据集里存的是同一种格式。"""
    repo = tmp_path / "image" / "testbed"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text(APP)
    (repo / "tests" / "test_app.py").write_text(TESTS)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    (repo / "app.py").write_text(APP.replace("return 1", "return 2 * x"))
    patch = git(repo, "diff")
    git(repo, "checkout", "--", "app.py")
    new_test = "def test_double():\n    assert app.double(2) == 4\n\n\ndef test_identity"
    (repo / "tests" / "test_app.py").write_text(TESTS.replace("def test_identity", new_test, 1))
    test_patch = git(repo, "diff")
    git(repo, "checkout", "--", "tests")
    monkeypatch.setenv("FAKE_DOCKER_TEMPLATE", str(tmp_path / "image"))
    monkeypatch.setenv("FAKE_DOCKER_REPO", "/testbed")
    return {"base": base, "patch": patch, "test_patch": test_patch}


def instance(gold: dict, fixed: bool = True) -> dict:
    """数据集里的一道题：id 里有大写字母和 __，problem_statement 的两头有空格。"""
    return {
        "instance_id": ID,
        "problem_statement": "\ndouble() returns 1 for every input.\n",
        "patch": gold["patch"] if fixed else gold["patch"].replace("return 2 * x", "return 3"),
    }


def spec(gold: dict) -> SimpleNamespace:
    """make_test_spec 给这道题生成的东西里，task_of 用到的是这几项。eval_script 照官方的骨架写
    （swegym/harness/test_spec.py 的 make_eval_script_list）：恢复测试文件 → 打测试补丁 → 跑测试 → 再恢复。
    官方的测试命令是 pytest -rA，这里换成 TESTS 自己打印汇总行。"""
    return SimpleNamespace(
        arch="x86_64",
        FAIL_TO_PASS=["tests/test_app.py::test_double"],
        PASS_TO_PASS=["tests/test_app.py::test_identity"],
        eval_script=f"""#!/bin/bash
set -xo pipefail
git checkout {gold['base']} tests/test_app.py
git apply -v - <<'EOF_114329324912'
{gold['test_patch']}EOF_114329324912
PYTHONPATH=. python tests/test_app.py
git checkout {gold['base']} tests/test_app.py
""",
    )


def run_main(monkeypatch, argv: list[str], rows: list, root: Path) -> None:
    """跑一遍 prepare.py 的 main：rows 是 instances() 的返回值，例子目录是 root/example。"""
    main = prepare["main"]
    (root / "example").mkdir(parents=True, exist_ok=True)
    for name, value in {"instances": lambda split: rows, "HERE": root / "example", "ROOT": root}.items():
        monkeypatch.setitem(main.__globals__, name, value)
    monkeypatch.setattr(sys, "argv", ["prepare.py", *argv])
    main()


def test_task_of_turns_an_instance_into_a_task(gold):
    task = prepare["task_of"](instance(gold), spec(gold), "train")

    assert task["id"] == ID
    assert task["instruction"] == "double() returns 1 for every input."  # 去掉两头的空白
    assert task["image"] == "xingyaoww/sweb.eval.x86_64.project-monai_s_monai-1:latest"  # 全小写，__ 换成 _s_
    assert (task["repo"], task["setup"]) == ("/testbed", "export PATH=/opt/miniconda3/envs/testbed/bin:$PATH")
    assert task["test"] == {
        "script": spec(gold).eval_script,
        "fail_to_pass": ["tests/test_app.py::test_double"],
        "pass_to_pass": ["tests/test_app.py::test_identity"],
    }
    assert "return 2 * x" not in json.dumps(task)  # 标准答案不进任务


def test_verify_runs_the_gold_patch_through_the_same_grading_path_as_a_rollout(gold, fake_docker, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    assert prepare["verify"](instance(gold), spec(gold), "train", out_dir) == (ID, 1.0)

    sid = f"rondo-verify-{ID}"
    assert "return 2 * x" in (out_dir / f"{sid}.patch.diff").read_text()
    output = (out_dir / f"{sid}.test.txt").read_text()
    assert "PASSED tests/test_app.py::test_double\n" in output
    assert "PASSED tests/test_app.py::test_identity\n" in output
    assert not any(fake_docker.iterdir())  # 它自己的容器和评分用的干净容器都关了


def test_verify_scores_a_patch_that_does_not_fix_the_bug_as_zero(gold, fake_docker, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    assert prepare["verify"](instance(gold, fixed=False), spec(gold), "train", out_dir) == (ID, 0.0)
    output = (out_dir / f"rondo-verify-{ID}.test.txt").read_text()
    assert "FAILED tests/test_app.py::test_double - AssertionError\n" in output


def test_prepare_writes_tasks_jsonl_without_the_gold_patches_then_pulls(gold, fake_docker, tmp_path, monkeypatch):
    rows = [(instance(gold), spec(gold)), (instance(gold) | {"instance_id": "a__b-2"}, spec(gold))]
    run_main(monkeypatch, [], rows, tmp_path)

    text = (tmp_path / "example" / "tasks.jsonl").read_text()
    tasks = [json.loads(line) for line in text.splitlines()]
    assert [task["id"] for task in tasks] == [ID, "a__b-2"]
    assert "return 2 * x" not in text  # 标准答案不进任务文件
    images = sorted(task["image"] for task in tasks)
    assert docker_calls(tmp_path) == [call for image in images for call in (["image", "inspect", image], ["pull", image])]

    run_main(monkeypatch, ["--limit", "1"], rows, tmp_path)
    assert [json.loads(line)["id"] for line in (tmp_path / "example" / "tasks.jsonl").read_text().splitlines()] == [ID]


def test_validation_split_writes_its_own_file_with_the_official_swebench_images(gold, fake_docker, tmp_path, monkeypatch):
    """validation 是 SWE-bench 的 23 道题：镜像在 swebench 账号下，__ 写成 _1776_。任务文件另起一个名字，
    不动训练用的 tasks.jsonl。"""
    rows = [(instance(gold) | {"instance_id": "sqlfluff__sqlfluff-1625"}, spec(gold))]
    run_main(monkeypatch, ["--split", "validation"], rows, tmp_path)

    text = (tmp_path / "example" / "tasks.validation.jsonl").read_text()
    assert [json.loads(line)["image"] for line in text.splitlines()] == ["swebench/sweb.eval.x86_64.sqlfluff_1776_sqlfluff-1625:latest"]
    assert not (tmp_path / "example" / "tasks.jsonl").exists()

    run_main(monkeypatch, ["--split", "validation", "--verify"], rows, tmp_path / "verify")
    [out_dir] = (tmp_path / "verify" / "runs").iterdir()
    assert out_dir.name.endswith("-verify-validation")


def test_verify_mode_fails_loudly_when_a_gold_patch_does_not_score_one(gold, fake_docker, tmp_path, monkeypatch, capsys):
    rows = [(instance(gold), spec(gold)), (instance(gold, fixed=False) | {"instance_id": "a__b-2"}, spec(gold))]
    with pytest.raises(SystemExit) as stopped:
        run_main(monkeypatch, ["--verify"], rows, tmp_path)
    assert "1 道题的标准答案没得 1：['a__b-2']" in stopped.value.code

    [out_dir] = (tmp_path / "runs").iterdir()
    assert re.fullmatch(r"\d{8}-\d{6}-verify-train", out_dir.name)
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(f"rondo-verify-{i}.{kind}" for i in (ID, "a__b-2") for kind in ("patch.diff", "test.txt"))
    assert capsys.readouterr().out.splitlines() == [f"1  {ID}", "0  a__b-2"]
    assert not any(fake_docker.iterdir())

    run_main(monkeypatch, ["--verify"], rows[:1], tmp_path / "again")  # 都得 1 的话正常结束
    assert not any(fake_docker.iterdir())


def test_preparation_uses_the_server_training_pool_and_the_verified_validation_split():
    included = prepare["included"]
    assert not included({"repo": "Project-MONAI/MONAI", "instance_id": ID}, "train")
    assert included({"repo": "getmoto/moto", "instance_id": "getmoto__moto-5200"}, "train")
    assert included({"instance_id": "pydicom__pydicom-901"}, "validation")
    assert not included({"instance_id": "pydicom__pydicom-1139"}, "validation")


@pytest.fixture
def example_config(tmp_path):
    for name in ("config.yaml", "tasks_240.py", "tasks.py"):
        shutil.copy(EXAMPLE / name, tmp_path / name)
    return tmp_path / "config.yaml"


@pytest.mark.parametrize("legacy", [False, True], ids=["240", "legacy-293"])
def test_config_loads_one_epoch_in_dataset_order(example_config, legacy):
    tasks = [{"id": f"getmoto__moto-{k}", "repo": "/testbed"} for k in range(240)]
    monai = [{"id": f"Project-MONAI__MONAI-{k}"} for k in range(53)]
    rows = tasks[:100] + monai + tasks[100:] if legacy else tasks
    example_config.with_name("tasks.jsonl").write_text("".join(json.dumps(task) + "\n" for task in rows))

    cfg = config.load(example_config)
    assert cfg.tasks == tasks
    assert cfg.steps == 60 and cfg.steps * cfg.tasks_per_step == len(cfg.tasks)
    assert (cfg.harness, cfg.tasks_per_step, cfg.sessions_per_task, cfg.concurrency, cfg.save_every) == ("codex", 4, 16, 32, 6)
    assert cfg.swanlab == {"project": "rondo-rl", "name": "swegym-grpo", "mode": "online"}


@pytest.mark.parametrize("ids", [list(range(8)), [*range(239), 0]], ids=["smoke-8", "duplicate"])
def test_full_config_rejects_incomplete_pools_before_training(example_config, ids):
    tasks = [{"id": f"getmoto__moto-{k}"} for k in ids]
    example_config.with_name("tasks.jsonl").write_text("".join(json.dumps(task) + "\n" for task in tasks))
    with pytest.raises(ValueError, match="240 道不同的题"):
        config.load(example_config)
    assert runpy.run_path(str(example_config.with_name("tasks.py")))["tasks"] == tasks
