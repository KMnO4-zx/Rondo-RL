"""eval.py：reward 在这里算。容器是假的 docker，patch 和 git 都是真的。"""

import subprocess

from rondo import box, eval
from test_box import SID, docker_calls

COMMAND_TASK = {
    "id": "hello",
    "image": "img",
    "repo": "/work",
    "test": {"command": 'test "$(cat hello.txt)" = hello'},  # 在 repo 目录下执行
}
# 评分脚本：照 pytest -rA 的样子打印汇总行
SCRIPT = """if grep -q 'return 2 \\* x' app.py; then
    echo "PASSED tests/test_app.py::test_double"
else
    echo "FAILED tests/test_app.py::test_double - assert 1 == 4"
fi
echo "PASSED tests/test_app.py::test_identity"
"""
SCRIPT_TASK = {
    "repo": "/testbed",
    "image": "img",
    "test": {
        "script": SCRIPT,
        "fail_to_pass": ["tests/test_app.py::test_double"],
        "pass_to_pass": ["tests/test_app.py::test_identity"],
    },
}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def image_with_repo(tmp_path, monkeypatch) -> None:
    """镜像 = 一个带 git 仓库 /testbed 的目录；新容器从它拷出来。"""
    repo = tmp_path / "image" / "testbed"
    repo.mkdir(parents=True)
    (repo / "app.py").write_text("def double(x):\n    return 1\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    monkeypatch.setenv("FAKE_DOCKER_TEMPLATE", str(tmp_path / "image"))
    monkeypatch.setenv("FAKE_DOCKER_REPO", "/testbed")


def test_grade_reads_the_summary_lines():
    output = (
        "\x1b[32mPASSED\x1b[0m tests/test_a.py::test_fix\n"
        "PASSED ../../testbed/tests/test_b.py::test_ok\n"  # 路径前缀不同也能对上
        "XFAIL tests/test_b.py::test_xf - reason\n"
        "FAILED tests/test_c.py::test_other - AssertionError: boom\n"
    )
    test = {
        "fail_to_pass": ["tests/test_a.py::test_fix"],
        "pass_to_pass": ["tests/test_b.py::test_ok", "tests/test_b.py::test_xf", "tests/test_d.py::test_params[{'a': 1}]"],
    }
    assert eval.grade(output + "PASSED tests/test_d.py::test_params[{'a': 1}]\n", test)
    # 列出的测试失败、没跑到、同一条既过又挂，都不过
    assert not eval.grade(output.replace("PASSED tests/test_a.py::test_fix", "FAILED tests/test_a.py::test_fix - x"), test)
    assert not eval.grade(output.replace("tests/test_b.py::test_ok", "tests/test_b.py::test_missing"), test)
    assert not eval.grade(output.replace("XFAIL tests/test_b.py::test_xf", "ERROR tests/test_b.py::test_xf"), test)
    assert not eval.grade("", test)


def test_grade_matches_names_that_the_dataset_truncated_at_a_space():
    # SWE-Gym 的 FAIL_TO_PASS / PASS_TO_PASS 是把日志行按空格切开取的第一段：参数化用例的 id 里有空格时，名字只剩前半截
    # （moto-6178 的 test_brackets 参数是 "(job_id = :id) and start_date = :sk" 这样的表达式）
    prefix = "tests/test_dynamodb/models/test_key_condition_expression_parser.py::TestHashAndRangeKey::test_brackets"
    ecs = "tests/test_ecs/test_ecs_boto3.py::test_list_unknown_service"
    output = (
        f"PASSED {prefix}[(job_id = :id) and start_date = :sk]\n"
        f"PASSED ../../testbed/{prefix}[(job_id = :id) and (start_date = :sk)]\n"
        f"PASSED {prefix}[job_id = :id and (start_date = :sk)]\n"
        f"PASSED {ecs}[no args]\n"
        f"PASSED {ecs}[unknown]\n"
    )
    test = {"fail_to_pass": [f"{prefix}[(job_id", f"{prefix}[job_id"], "pass_to_pass": [f"{ecs}[no", f"{ecs}[unknown]"]}
    assert eval.grade(output, test)
    # 一个截断名对上了两个用例：挂了一个就不过
    one_failed = output.replace(f"PASSED ../../testbed/{prefix}[(job_id", f"FAILED ../../testbed/{prefix}[(job_id")
    assert not eval.grade(one_failed, test)
    # 截断处要正好是空格：test_list_unknown_service[no 不会被 [none] 蒙混过去；没截断的名字只按完整的对
    assert not eval.grade(output.replace("[no args]", "[none]"), test)
    assert not eval.grade(output, {"fail_to_pass": [f"{prefix}[(job_id = :id)]"], "pass_to_pass": []})
    # 截断后的那一段正好以 ] 收尾，看不出是截断名（sqlfluff-1517：bits[OFFSET(0)] + 7 只留下 bits[OFFSET(0)]）：同样按前缀对
    sql = "test/dialects/ansi_test.py::test__dialect__ansi_specific_segment_parses"
    name = f"{sql}[ExpressionSegment-bits[OFFSET(0)]"
    listed = {"fail_to_pass": [name], "pass_to_pass": []}
    assert eval.grade(f"PASSED {name} + 7]\n", listed)
    assert not eval.grade(f"FAILED {name} + 7]\n", listed)
    assert not eval.grade(f"PASSED {name}x]\n", listed)  # 截断处不是空格：是另一个用例


def test_command_test_passes_when_the_command_exits_zero(fake_docker, tmp_path):
    box.start(SID, "img")
    assert eval.score(SID, COMMAND_TASK, 10, tmp_path) == 0.0
    assert "No such file" in (tmp_path / f"{SID}.test.txt").read_text()

    work = fake_docker / SID / "fs" / "work"
    work.mkdir()
    (work / "hello.txt").write_text("hello\n")
    assert eval.score(SID, COMMAND_TASK, 10, tmp_path) == 1.0
    assert (tmp_path / f"{SID}.test.txt").read_text() == ""
    assert docker_calls(tmp_path)[-1] == ["exec", SID, "bash", "-c", f'cd /work && {COMMAND_TASK["test"]["command"]}']


def test_script_test_applies_the_patch_in_a_clean_container(fake_docker, tmp_path, monkeypatch):
    image_with_repo(tmp_path, monkeypatch)
    box.start(SID, "img")
    repo = fake_docker / SID / "fs" / "testbed"
    (repo / "app.py").write_text("def double(x):\n    return 2 * x\n")  # agent 的修复
    (repo / "test_new.py").write_text("def test_new():\n    pass\n")  # 新文件也要进 patch
    (repo / ".claude").mkdir()
    (repo / ".claude" / "settings.local.json").write_text("{}")  # harness 自己建的，不算 agent 的改动

    assert eval.score(SID, SCRIPT_TASK, 10, tmp_path) == 1.0
    patch = (tmp_path / f"{SID}.patch.diff").read_text()
    assert "return 2 * x" in patch and "test_new.py" in patch and ".claude" not in patch
    assert (tmp_path / f"{SID}.test.txt").read_text() == (
        "PASSED tests/test_app.py::test_double\nPASSED tests/test_app.py::test_identity\n"
    )
    assert not (fake_docker / f"{SID}-eval").exists()  # 干净容器用完就删
    assert "return 2 * x" in (repo / "app.py").read_text()  # session 的容器没动
    runs = [c for c in docker_calls(tmp_path) if c[0] == "run"]
    assert [c[c.index("--name") + 1] for c in runs] == [SID, f"{SID}-eval"]
    assert runs[0][runs[0].index("-v") + 1 :] == runs[1][runs[1].index("-v") + 1 :]  # 同一个镜像、同样的挂载


def test_script_test_with_an_empty_patch_scores_zero_without_a_clean_container(fake_docker, tmp_path, monkeypatch):
    image_with_repo(tmp_path, monkeypatch)
    box.start(SID, "img")
    (fake_docker / SID / "fs" / "testbed" / ".codex").mkdir()  # harness 建了目录，但 agent 什么都没改

    assert eval.score(SID, SCRIPT_TASK, 10, tmp_path) == 0.0
    assert (tmp_path / f"{SID}.patch.diff").read_text() == ""
    assert not (tmp_path / f"{SID}.test.txt").exists()
    assert len([c for c in docker_calls(tmp_path) if c[0] == "run"]) == 1


def test_script_test_with_a_patch_that_does_not_apply(fake_docker, tmp_path, monkeypatch):
    image_with_repo(tmp_path, monkeypatch)
    box.start(SID, "img")
    repo = fake_docker / SID / "fs" / "testbed"
    (repo / "app.py").write_text("def double(x):\n    return 2 * x\n")
    # 干净容器里的仓库和 patch 的基准不一样了
    (tmp_path / "image" / "testbed" / "app.py").write_text("# base moved on\ndef double(x):\n    return 1\n")

    assert eval.score(SID, SCRIPT_TASK, 10, tmp_path) == 0.0
    assert "patch does not apply" in (tmp_path / f"{SID}.test.txt").read_text()
    assert not (fake_docker / f"{SID}-eval").exists()
