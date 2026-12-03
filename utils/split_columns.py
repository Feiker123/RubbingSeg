# -*- coding: utf-8 -*-
"""
基于去边的结果，把每张图按宽度等分为 4 列（不做定位，单纯等分）。

输入：{data_dir}/去边/*.png
输出：{data_dir}/分列/{页:02d}_{列:02d}.png（列 1-4 从右到左）
"""
import cv2
import numpy as np
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent          # utils/
DEFAULT_DATA_DIR = BASE.parent / "欧阳询_醴泉铭"  # 数据根目录（可被 main.py 覆盖）

COLS = 4


def imread_cn(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        p.write_bytes(buf.tobytes())
    return ok


def natural_key(f):
    """按文件名末尾的数字自然排序（1,2,...,10,11，而不是 1,10,11,...,2）。"""
    return int(re.findall(r"\d+", f.stem)[-1])


def run(data_dir=DEFAULT_DATA_DIR, cols=None):
    cols = COLS if cols is None else int(cols)
    src = data_dir / "去边"
    out = data_dir / "分列"
    out.mkdir(exist_ok=True)

    files = sorted(src.glob("*.png"), key=natural_key)
    print(f"共 {len(files)} 张，每张按宽度等分 {cols} 列 -> {out}")
    total = 0
    for idx, f in enumerate(files, 1):
        img = imread_cn(f)
        H, W = img.shape[:2]
        for c in range(cols):
            x1 = int(round(W * c / cols))
            x2 = int(round(W * (c + 1) / cols))
            strip = img[:, x1:x2]
            col_no = cols - c  # 从右到左编号：右1 左cols
            imwrite_cn(out / f"{idx:02d}_{col_no:02d}.png", strip)
            total += 1
        print(f"  第{idx:2d}张: {W}x{H} -> 每列宽 {W//cols}px")

    print(f"完成，共 {total} 列 -> {out}")
    return out


def main():
    run(DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
