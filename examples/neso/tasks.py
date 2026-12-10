"""Neso 自建替代训练池；先运行 generate_tasks.py 生成同目录的 tasks.jsonl。"""

import json
from pathlib import Path

path = Path(__file__).with_name("tasks.jsonl")
if not path.exists():
    raise FileNotFoundError("Run examples/neso/generate_tasks.py in the Neso LIBERO image first")
tasks = [json.loads(line) for line in path.read_text().splitlines()]
