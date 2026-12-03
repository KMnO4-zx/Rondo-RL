# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4", "numpy", "pillow"]
# ///
"""左图比较 SWE-Gym 测试集上的 avg@16 与 pass@16，右图比较每道题的通过次数。

    uv run blog/swegym_grpo/plot_eval_progress.py
    uv run blog/swegym_grpo/plot_eval_progress.py --lang en
    uv run blog/swegym_grpo/plot_eval_progress.py --eval-dir runs/<评测目录> --label "60 step"

默认逐题数据来自评测截图，step-29 和 step-59 分别对应完成 30 和 60 个训练步的检查点。
Base 沿用 runs/20261130-182450 的结果。--eval-dir 可用另一轮 *.result.json 替换最后一个检查点。
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.image import BboxImage
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import Bbox, TransformedBbox
from PIL import Image, ImageFilter


ATTEMPTS = 16


class TaskCounts(NamedTuple):
    base: int
    step30: int
    step60: int
    hy4_flash: int


# 每个数是该模型在这道题的 16 次尝试中通过测试的次数。
SNAPSHOT = {
    "pydicom-1694": TaskCounts(12, 15, 16, 16),
    "sqlfluff-2419": TaskCounts(14, 15, 16, 5),
    "marshmallow-1343": TaskCounts(3, 13, 15, 16),
    "marshmallow-1359": TaskCounts(0, 4, 6, 16),
    "pydicom-1256": TaskCounts(1, 4, 10, 16),
    "astroid-1268": TaskCounts(2, 3, 7, 13),
    "astroid-1333": TaskCounts(0, 3, 1, 16),
    "sqlfluff-1517": TaskCounts(0, 2, 2, 16),
    "astroid-1196": TaskCounts(1, 1, 3, 16),
    "pydicom-901": TaskCounts(0, 0, 0, 16),
    "astroid-1866": TaskCounts(0, 0, 0, 15),
    "astroid-1978": TaskCounts(0, 0, 0, 13),
    "sqlfluff-1625": TaskCounts(0, 0, 0, 16),
    "sqlfluff-1733": TaskCounts(0, 0, 0, 8),
    "sqlfluff-1763": TaskCounts(0, 0, 0, 16),
}
IMAGES_DIR = Path(__file__).parent / "images"
INK, BASE, BLUE = "#202020", "#A9AFB8", "#3B82F6"
BASE_MARKER = "#69727E"
MID_BLUE, MID_EDGE = "#A3C5EF", "#50749E"
FINAL_EDGE = "#204F94"
HY4, HY4_EDGE = "#E8AB68", "#8E511C"


def figure_backdrop(width: int, height: int) -> tuple[Image.Image, int, int]:
    # Use the same shadow and margins as the 960 px wide blog diagrams.
    scale = width / 960
    side, top, bottom = (round(pixels * scale) for pixels in (20, 15, 25))
    size = width + 2 * side, height + top + bottom
    shadow_top = top + round(5 * scale)
    mask = Image.new("L", size)
    mask.paste(255, (side, shadow_top, side + width, shadow_top + height))
    frame = Image.new("RGBA", size)
    frame.putalpha(mask.filter(ImageFilter.GaussianBlur(6 * scale)).point(lambda a: round(0.2 * a)))
    frame.paste("white", (side, top, side + width, top + height))
    return frame, side, top


def save_figure(fig, output: Path) -> None:
    dpi = 300
    width, height = (round(inches * dpi) for inches in fig.get_size_inches())
    frame, left, top = figure_backdrop(width, height)
    if output.suffix.lower() == ".png":
        # Place the original Agg pixels at an integer offset.
        fig.set_dpi(dpi)
        fig.set_facecolor("white")
        fig.canvas.draw()
        pixels = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
        frame.paste(pixels, (left, top))
        plt.imsave(output, np.asarray(frame), dpi=dpi)
        return

    # Keep the plot's text and lines as vector objects in SVG and PDF.
    bottom = frame.height - height - top
    extent = Bbox.from_bounds(-left / width, -bottom / height, frame.width / width, frame.height / height)
    backdrop = BboxImage(TransformedBbox(extent, fig.transFigure), origin="upper",
                         interpolation="none", zorder=-1)
    backdrop.set_data(frame)
    fig.add_artist(backdrop)
    page = Bbox.from_bounds(-left / dpi, -bottom / dpi, frame.width / dpi, frame.height / dpi)
    fig.savefig(output, dpi=dpi, facecolor="none", bbox_inches=page)


def read_evaluation(directory: Path) -> dict[str, int]:
    files = sorted(directory.glob("*.result.json")) or sorted(directory.glob("step-*/*.result.json"))
    if not files:
        raise ValueError(f"{directory} 中找不到逐次评测的 *.result.json")
    rewards = defaultdict(list)
    seen = set()
    for file in files:
        result = json.loads(file.read_text(encoding="utf-8"))
        task = result["task"].rsplit("__", 1)[-1]
        if result["sid"] in seen or result["reward"] not in (0, 1):
            raise ValueError(f"{file} 的 session 重复或 reward 不是 0/1")
        seen.add(result["sid"])
        rewards[task].append(result["reward"])
    if rewards.keys() != SNAPSHOT.keys() or any(len(values) != ATTEMPTS for values in rewards.values()):
        raise ValueError(f"需要测试集里的全部 {len(SNAPSHOT)} 道题，每题各完成 {ATTEMPTS} 次评测")
    return {task: int(sum(values)) for task, values in rewards.items()}


def label_bar(axis, x: float, count: int, denominator: int, *, below: bool = False, color: str = INK) -> None:
    rate = 100 * count / denominator
    value_offset, count_offset = (-2, -14) if below else (14, 2)
    align = "top" if below else "bottom"
    axis.annotate(f"{rate:.1f}%", (x, rate), xytext=(0, value_offset), textcoords="offset points",
                  ha="center", va=align, fontsize=11.5, color=color)
    axis.annotate(f"{count}/{denominator}", (x, rate), xytext=(0, count_offset), textcoords="offset points",
                  ha="center", va=align, fontsize=9.5, color=color)


def draw_overall(axis, metrics: tuple[tuple[list[int], int], ...], tied_label: str) -> None:
    width = 0.245
    for group, (counts, denominator) in enumerate(metrics):
        base, mid, final, hy4 = counts
        for x, count, color, hatch in ((group - 0.275, base, BASE, None), (group + 0.275, hy4, HY4, "..")):
            axis.bar(x, 100 * count / denominator, width=width, color=color, edgecolor=INK, hatch=hatch)
            label_bar(axis, x, count, denominator)

        mid_rate, final_rate = (100 * count / denominator for count in (mid, final))
        axis.bar(group, mid_rate, width=width, color=MID_BLUE, edgecolor=INK)
        if final > mid:
            axis.bar(group, final_rate - mid_rate, bottom=mid_rate, width=width,
                     color=BLUE, edgecolor=FINAL_EDGE, hatch="///")
        # The cap shows the measured final rate even when a later checkpoint ties or falls below step 30.
        axis.hlines(final_rate, group - width / 2, group + width / 2, color=FINAL_EDGE, linewidth=1.5, zorder=3)
        label_bar(axis, group, final, denominator, below=14 <= final_rate < mid_rate, color=FINAL_EDGE)
        if mid != final:
            label_bar(axis, group, mid, denominator, below=mid < final)
        else:
            axis.annotate(tied_label, (group, mid_rate), xytext=(0, -4), textcoords="offset points",
                          ha="center", va="top", fontsize=8.5, color=FINAL_EDGE)

    peak = max(100 * max(counts) / denominator for counts, denominator in metrics)
    axis.set_ylim(0, max(100, peak + 13))
    axis.set_yticks(range(0, 101, 20))
    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_xlim(-0.57, 1.57)
    axis.grid(axis="y", color="#C7C7C7", linestyle="-.", linewidth=0.8, alpha=0.75)


def draw_tasks(axis, base: dict[str, int], midpoint: dict[str, int], checkpoint: dict[str, int], hy4: dict[str, int],
               qwen_header: str) -> None:
    tasks = sorted(base, key=lambda task: (base[task] - checkpoint[task], -checkpoint[task], task))
    qwen_col, hy4_col = 1.135, 1.335
    for row, task in enumerate(tasks):
        before, mid, after = base[task], midpoint[task], checkpoint[task]
        if after >= hy4[task]:
            # Extend the band behind the task name and both count columns.
            axis.axhspan(row - 0.44, row + 0.44, xmin=-0.30, xmax=hy4_col + 0.06,
                         facecolor="#6BBC79", alpha=0.22, edgecolor="none", clip_on=False, zorder=0)
        axis.plot([before, mid], [row, row], color=MID_BLUE, linewidth=2.1, solid_capstyle="round")
        axis.plot([mid, after], [row, row], color=BLUE, linewidth=2.1, solid_capstyle="round")
        # At ties the outline, square corners and central dot are all visible.
        axis.scatter(hy4[task], row, marker="D", s=67, facecolor=HY4, edgecolor=HY4_EDGE, linewidth=0.85, zorder=2.5)
        axis.scatter(before, row, s=70, facecolor="white", edgecolor=BASE_MARKER, linewidth=1.2, zorder=3)
        axis.scatter(mid, row, marker="s", s=34, facecolor=MID_BLUE, edgecolor=MID_EDGE, linewidth=0.8, zorder=4)
        axis.scatter(after, row, s=21, facecolor=BLUE, edgecolor=FINAL_EDGE, linewidth=0.55, zorder=5)
        axis.text(qwen_col, row, f"{before} → {mid} → {after}", transform=axis.get_yaxis_transform(),
                  ha="center", va="center", fontsize=10)
        axis.text(hy4_col, row, str(hy4[task]), transform=axis.get_yaxis_transform(),
                  ha="center", va="center", fontsize=10, color=HY4_EDGE)
    for x, title, color in ((qwen_col, qwen_header, INK), (hy4_col, "hy4-flash", HY4_EDGE)):
        axis.text(x, 1.015, title, transform=axis.transAxes, ha="center", va="bottom", fontsize=9.5, color=color)
    axis.set_xlim(-0.5, ATTEMPTS + 0.5)
    axis.set_xticks(range(0, ATTEMPTS + 1, 4))
    axis.set_ylim(len(tasks) - 0.45, -0.55)
    axis.set_yticks(range(len(tasks)), tasks)
    axis.tick_params(axis="y", length=0, pad=7, labelsize=11)
    axis.grid(axis="x", color="#C7C7C7", linestyle="-.", linewidth=0.8, alpha=0.75)


def plot(checkpoint: dict[str, int], checkpoint_label: str | None, output: Path, *, lang: str = "zh") -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    latin = next(name for name in ("Times New Roman", "STIXGeneral", "DejaVu Serif") if name in available)
    families = ("Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", "SimSun",
                "STSong", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei",
                "Hiragino Sans GB", "WenQuanYi Micro Hei", "Arial Unicode MS")
    cjk = next((name for name in families if name in available), None)

    def label(chinese: str, english: str) -> str:
        return chinese if lang == "zh" and cjk else english

    checkpoint_label = checkpoint_label or label("评测检查点", "Checkpoint")
    base = {task: counts.base for task, counts in SNAPSHOT.items()}
    midpoint = {task: counts.step30 for task, counts in SNAPSHOT.items()}
    hy4 = {task: counts.hy4_flash for task, counts in SNAPSHOT.items()}
    task_count = len(base)
    total = ATTEMPTS * task_count
    models = (base, midpoint, checkpoint, hy4)
    attempts_passed = [sum(model.values()) for model in models]
    tasks_solved = [sum(n > 0 for n in model.values()) for model in models]
    metrics = ((attempts_passed, total), (tasks_solved, task_count))

    with plt.rc_context({
        "font.family": [latin, cjk] if cjk else [latin],
        "font.size": 11, "text.color": INK, "axes.edgecolor": INK,
        "axes.linewidth": 1.0, "hatch.linewidth": 0.85,
        "svg.fonttype": "path", "pdf.fonttype": 42,
    }):
        fig, (overall, detail) = plt.subplots(1, 2, figsize=(14.0, 6.9), width_ratios=(0.96, 1.04))
        fig.subplots_adjust(left=0.068, right=0.858, top=0.772, bottom=0.163, wspace=0.47)
        fig.suptitle(label("SWE-Gym · GRPO 测试集评测", "SWE-Gym · GRPO Test Set Evaluation"),
                     fontsize=20, y=0.975)
        subtitle = label(
            f"同一测试集，共 {task_count} 道题 · 每题 {ATTEMPTS} 次尝试 · 每个模型共 {total} 次尝试",
            f"Same {task_count}-task test set · {ATTEMPTS} attempts per task · {total} attempts per model",
        )
        fig.text(0.5, 0.916, subtitle, ha="center", va="top", fontsize=11, color="#555555")
        handles = [
            (Patch(facecolor=BASE, edgecolor=INK),
             Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=BASE_MARKER, mew=1.25)),
            (Patch(facecolor=MID_BLUE, edgecolor=INK),
             Line2D([], [], ls="", marker="s", ms=5.8, mfc=MID_BLUE, mec=MID_EDGE, mew=0.8)),
            (Patch(facecolor=BLUE, edgecolor=FINAL_EDGE, hatch="///"),
             Line2D([], [], ls="", marker="o", ms=4.6, mfc=BLUE, mec=FINAL_EDGE, mew=0.55)),
            (Patch(facecolor=HY4, edgecolor=INK, hatch=".."),
             Line2D([], [], ls="", marker="D", ms=6, mfc=HY4, mec=HY4_EDGE, mew=0.85)),
        ]
        labels = ["Qwen3.5-4B (Base)", "Qwen3.5-4B (30 step)", f"Qwen3.5-4B ({checkpoint_label})", "hy4-flash (OpenRouter)"]
        fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.18)},
                   loc="upper center", bbox_to_anchor=(0.5, 0.881), ncol=4, frameon=False,
                   handlelength=2.3, handletextpad=0.5, columnspacing=1.6)
        for axis in (overall, detail):
            axis.set_axisbelow(True)
            axis.tick_params(direction="in", top=True, right=True, length=4, width=0.8, pad=5)

        draw_overall(overall, metrics, label("持平", "Tied"))
        overall.set_title(label("(a)  整体通过率", "(a)  Overall pass rates"), fontsize=15, pad=10)
        overall.set_ylabel(label("通过率", "Pass rate"), fontsize=12)
        overall.set_xticks([0, 1], [
            label("avg@16\n通过的尝试占比", "avg@16\nSuccessful attempts"),
            label("pass@16\n至少解出一次的题目占比", "pass@16\nTasks solved at least once"),
        ])
        last_stage = "60" if checkpoint_label == "60 step" else label("本次", "Eval")
        draw_tasks(detail, base, midpoint, checkpoint, hy4, f"Base → 30 → {last_stage}")
        detail.set_title(label("(b)  逐题通过次数", "(b)  Successful attempts by task"), fontsize=15, pad=10)
        detail.set_xlabel(label(f"通过次数（每题 {ATTEMPTS} 次）", f"Successful attempts (out of {ATTEMPTS})"),
                          fontsize=12, labelpad=7)
        # Percentage-point changes use the original counts, before rounding the bar labels.
        avg_gain, pass_gain = (f"{100 * (counts[2] - counts[0]) / n:+.1f}".removesuffix(".0")
                               for counts, n in metrics)
        caption = label(
            f"深蓝横线标出 {checkpoint_label} 的成绩（相比 Base，avg@16 {avg_gain}、pass@16 {pass_gain} 个百分点）。"
            "右图按 Qwen 逐题增量排序，浅绿色表示该检查点在这道题上的通过次数追平或超过 hy4-flash。",
            f"The dark blue cap marks {checkpoint_label} ({avg_gain} pp on avg@16, {pass_gain} pp on pass@16 vs. Base). "
            "Tasks are ranked by Qwen’s gain. Green rows mark tasks where this checkpoint matched or beat hy4-flash.",
        )
        fig.text(0.5, 0.033, caption, ha="center", va="bottom", fontsize=10, color="#555555")
        output.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, output)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="绘图语言和默认输出目录")
    parser.add_argument("--eval-dir", type=Path, help="可选的新检查点评测目录，含逐次 *.result.json")
    parser.add_argument("--label", help="图例中的检查点名称")
    parser.add_argument("--output", type=Path, help="输出文件，可用 PNG 或 SVG")
    args = parser.parse_args()
    if args.eval_dir:
        counts = read_evaluation(args.eval_dir)
        checkpoint_label = args.label
    else:
        counts = {task: result.step60 for task, result in SNAPSHOT.items()}
        checkpoint_label = args.label or "60 step"
    output = args.output or IMAGES_DIR / args.lang / "08-eval-progress.png"
    plot(counts, checkpoint_label, output, lang=args.lang)
    print(output)
