# -*- coding: utf-8 -*-
"""
碑帖切字流水线主入口。

把原始碑帖扫描图，依次经过 去边 → 分列 → 分块 → 去空白，切分成单个字块。

用法示例：
    python main.py                                   # 处理默认碑帖，执行全部步骤
    python main.py --folder 欧阳询_九成宫醴泉铭 --cols 4 --rows 8
    python main.py 分块                               # 从「分块」开始执行到结束（依赖前面已生成的中间结果）
    python main.py --only 分列                        # 只执行「分列」这一步
    python main.py 去空白 --dry-run                    # 只预览空白块，不移动文件

步骤（详见 README.md）：
    去边 border   碑帖/*.jpg        -> 去边/*.png
    分列 columns  去边/*.png        -> 分列/{页:02d}_{列:02d}.png
    分块 blocks   分列/*.png        -> 分块/{页}_{列}_{块}.png（默认按字缝自适应对齐）
    去空白 blank  分块/*.png        -> 分块/（仅保留有字的块）+ 空白/*.png
"""
import argparse
import sys
from pathlib import Path

# 保证无论从哪个目录运行，都能 import 到 utils 包
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils import (remove_white_border, split_columns, split_blocks,
                   remove_blank_blocks)

# ==================== 统一输入配置 ====================
# 要处理的碑帖文件夹名（位于项目根目录下），可用 --folder 覆盖
DATA_FOLDER = "欧阳询_虞恭公碑"

# 每页碑帖的网格：几列 × 几行（横竖切分的字数）
#   列 = 每页竖排的列数（split_columns 按宽度等分）
#   行 = 每列从上到下的字数（split_blocks 按高度等分）
GRID_COLS = 4    # 每页几列
GRID_ROWS = 8    # 每列几字（几行）
# =====================================================

# 步骤 key -> (中文名, 执行函数)
STEPS = {
    "border":  ("去边", remove_white_border.run),
    "columns": ("分列", split_columns.run),
    "blocks":  ("分块", split_blocks.run),
    "blank":   ("去空白", remove_blank_blocks.run),
}

# 流水线执行顺序
ORDER = ["border", "columns", "blocks", "blank"]

# 中文名 / 英文名 互查，便于命令行用中文名调用
ALIAS = {
    "去边": "border", "border": "border",
    "分列": "columns", "columns": "columns",
    "分块": "blocks", "blocks": "blocks",
    "去空白": "blank", "空白": "blank", "blank": "blank",
}


def resolve_step(name):
    key = ALIAS.get(name)
    if key is None:
        sys.exit(
            f"未知步骤：{name}（可选：去边/border、分列/columns、分块/blocks、"
            f"去空白/blank、all）"
        )
    return key


def run_step(key, args):
    label, fn = STEPS[key]
    data_dir = args.data_dir
    print(f"\n===== 步骤：{label} =====")
    if key == "columns":
        fn(data_dir, cols=args.cols)
    elif key == "blocks":
        fn(data_dir, blocks=args.rows, align=not args.no_align)
    elif key == "blank":
        fn(data_dir, remove_seals=args.remove_seals, delete=args.delete_blank,
           dry_run=args.dry_run, use_ocr=not args.no_ocr)
    else:
        fn(data_dir)
    print(f"===== {label} 完成 =====\n")


def main(argv=None):
    p = argparse.ArgumentParser(
        description="碑帖切字流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "step", nargs="?", default="all",
        help="要执行的步骤（默认 all：全部）。可用：去边/border、分列/columns、"
             "分块/blocks、去空白/blank。默认从该步骤执行到末尾。",
    )
    p.add_argument(
        "--folder", default=DATA_FOLDER,
        help=f"要处理的碑帖文件夹名（项目根目录下，默认：{DATA_FOLDER}）",
    )
    p.add_argument(
        "--cols", type=int, default=GRID_COLS,
        help=f"每页几列（默认：{GRID_COLS}）",
    )
    p.add_argument(
        "--rows", type=int, default=GRID_ROWS,
        help=f"每列几字/几行（默认：{GRID_ROWS}）",
    )
    p.add_argument(
        "--only", action="store_true",
        help="只执行指定步骤，不执行其后续步骤",
    )
    p.add_argument(
        "--no-align", action="store_true",
        help="分块时按高度机械等分（默认会自适应对齐字缝，避免把字切掉）",
    )
    # ---- 去空白步骤的选项 ----
    p.add_argument(
        "--remove-seals", action="store_true",
        help="去空白时连「只有印章、没有字」的块也一并去除（默认保留印章块）",
    )
    p.add_argument(
        "--delete-blank", action="store_true",
        help="空白块直接删除（默认移动到「空白/」文件夹，便于找回）",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="去空白时只检测并输出清单，不移动/删除任何文件",
    )
    p.add_argument(
        "--no-ocr", action="store_true",
        help="去空白时不调用 PaddleOCR，改用更保守的纯图像阈值（可能漏检细笔画字）",
    )
    args = p.parse_args(argv)

    if args.cols <= 0 or args.rows <= 0:
        sys.exit("错误：--cols 和 --rows 必须为正整数")

    data_dir = ROOT / args.folder
    if not data_dir.is_dir():
        sys.exit(f"错误：碑帖文件夹不存在 -> {data_dir}")
    args.data_dir = data_dir

    if args.step == "all":
        targets = ORDER
    else:
        key = resolve_step(args.step)
        targets = [key] if args.only else ORDER[ORDER.index(key):]

    print(f"碑帖文件夹：{data_dir}")
    print(f"每页网格：{args.cols} 列 × {args.rows} 行")
    print(f"执行步骤：{' -> '.join(STEPS[k][0] for k in targets)}")

    for k in targets:
        run_step(k, args)

    print("全部完成。")


if __name__ == "__main__":
    main()
