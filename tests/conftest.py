import os
import sys
from pathlib import Path

import pytest
from pytrio.model.tokenizer import get_tokenizer
from pytrio.protocol.control.model.download import DownloadConfig, DownloadSource

TESTS = Path(__file__).parent
TOKENIZER = "Qwen/Qwen3.5-4B"  # PyTRIO 上那个模型的 tokenizer


@pytest.fixture(scope="session")
def tokenizer():
    """Qwen/Qwen3.5-4B 的 tokenizer。用 SDK 自己的加载函数，和 PyTRIO 的 get_tokenizer() 是同一个：
    有本地缓存就用缓存（离线可跑），没有就从 ModelScope 下载（几 MB）。"""
    return get_tokenizer(DownloadConfig(sources={"modelscope": DownloadSource(repo=TOKENIZER)}))


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    """把假的 docker（fake_docker.py）和假的 harness（fake_harness.py）放到 PATH 最前面。
    返回放容器的目录：一个容器一个子目录，跑完之后这里应该是空的。
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {
        "docker": "fake_docker.py",
        "claude": "fake_harness.py",
        "codex": "fake_harness.py",
        "kimi": "fake_harness.py",
        "pi": "fake_harness.py",
        "opencode": "fake_harness.py",
        "dsh": "fake_harness.py",
    }
    for name, script in scripts.items():
        wrapper = bin_dir / name
        wrapper.write_text(
            f"#!{sys.executable}\n"
            f"import os, runpy\n"
            f"os.environ['FAKE_PROCESS'] = {name!r}\n"  # runpy 会改写 sys.argv[0]，名字走环境变量
            f"runpy.run_path({str(TESTS / script)!r}, run_name='__main__')\n"
        )
        wrapper.chmod(0o755)
    root = tmp_path / "containers"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DOCKER_ROOT", str(root))
    monkeypatch.setenv("FAKE_DOCKER_BIN", str(bin_dir))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(tmp_path / "docker.log"))
    monkeypatch.setenv("FAKE_DOCKER_REPO", "/work")
    return root
