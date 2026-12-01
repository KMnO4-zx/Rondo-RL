"""冒烟任务：让 harness 在容器里完成的一件小事。核心代码只认 id、instruction、image、repo、setup、test 这几个键。"""

tasks = [
    {
        "id": "hello",
        "instruction": "Create a file hello.txt in the repository containing exactly one line: hello",
        "image": "python:3.12-slim",
        "repo": "/work",  # harness 的工作目录
        "setup": "mkdir -p /work",
        # ① 测一条命令：harness 跑完后在同一个容器里（repo 目录下）执行，退出码 0 → reward 1
        "test": {"command": "test \"$(cat hello.txt)\" = hello"},
    }
]
