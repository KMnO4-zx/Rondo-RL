"""读取 prepare.py 生成的训练清单。小规模试跑可以配合 --limit 使用。"""

import json
from pathlib import Path

tasks = [json.loads(line) for line in Path(__file__).with_name("tasks.jsonl").read_text().splitlines()]
