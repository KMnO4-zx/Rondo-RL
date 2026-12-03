"""服务器 60 步训练用的题集。兼容旧版 prepare.py 生成的 293 题清单。"""

import runpy
from pathlib import Path

prepared = runpy.run_path(str(Path(__file__).with_name("tasks.py")))["tasks"]
tasks = [task for task in prepared if not task["id"].lower().startswith("project-monai__monai-")]
unique_count = len({task["id"] for task in tasks})
if len(tasks) != 240 or unique_count != 240:
    raise ValueError(
        f"60 步训练需要 240 道不同的题，当前清单筛选后有 {len(tasks)} 条记录、{unique_count} 道不同的题。"
        "请重新运行 examples/swegym_grpo/prepare.py，省略 --limit。"
        "用小样本试跑时，把配置中的 tasks 改为 tasks.py，并按题数调整 steps。"
    )
