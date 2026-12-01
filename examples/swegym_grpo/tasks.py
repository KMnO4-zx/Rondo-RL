"""SWE-Gym 的 293 道题。列表由 prepare.py 生成（tasks.jsonl，不进 git）：先跑它，这个文件才读得到。"""

import json
from pathlib import Path

tasks = [json.loads(line) for line in Path(__file__).with_name("tasks.jsonl").read_text().splitlines()]
