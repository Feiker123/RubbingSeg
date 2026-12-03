# -*- coding: utf-8 -*-
"""
单独的去边脚本：去掉每张碑帖图四周的纸张白边，只保留石面（暗区）。

输入：{data_dir}/碑帖/*.jpg
输出：{data_dir}/去边/*.png（与原名同，去掉了四周白边）
"""
import cv2
import numpy as np
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent          # utils/
DEFAULT_DATA_DIR = BASE.parent / "欧阳询_醴泉铭"  # 数据根目录（可被 main.py 覆盖）


def imread_cn(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        p.write_bytes(buf.tobytes())
    return ok


def dark_bbox(gray):
    """返回石面（暗区）包围盒 (x0, x1, y0, y1)，用于去边。"""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    H, W = bw.shape
    cs = (bw > 0).sum(axis=0)  # 每列亮像素数
    rs = (bw > 0).sum(axis=1)  # 每行亮像素数
    dark_c = np.where(cs < 0.5 * H)[0]
    dark_r = np.where(rs < 0.5 * W)[0]
    if len(dark_c) == 0 or len(dark_r) == 0:
        return 0, W - 1, 0, H - 1
    return dark_c.min(), dark_c.max(), dark_r.min(), dark_r.max()


def natural_key(f):
    """按文件名末尾的数字自然排序（1,2,...,10,11，而不是 1,10,11,...,2）。"""
    return int(re.findall(r"\d+", f.stem)[-1])


def run(data_dir=DEFAULT_DATA_DIR):
    src = data_dir / "碑帖"
    out = data_dir / "去边"
    out.mkdir(exist_ok=True)

    files = sorted(src.glob("*.jpg"), key=natural_key)
    print(f"共 {len(files)} 张，去边后输出到 {out}")
    for f in files:
        img = imread_cn(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        x0, x1, y0, y1 = dark_bbox(gray)
        cropped = img[y0:y1 + 1, x0:x1 + 1]
        imwrite_cn(out / (f.stem + ".png"), cropped)
        print(f"  {f.name}: {img.shape[1]}x{img.shape[0]} -> {cropped.shape[1]}x{cropped.shape[0]}")
    print("完成")
    return out


def main():
    run(DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
