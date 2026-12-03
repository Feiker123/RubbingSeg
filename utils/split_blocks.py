# -*- coding: utf-8 -*-
"""
基于分列的每一列，把每列切成 N 个单字块。

默认采用「自适应对齐」：不再机械等分，而是
    1) 统计每行的墨迹量（排除印章、排除大面积白斑），得到纵向墨迹曲线；
    2) 在期望等分线附近寻找墨迹低谷（字与字之间的空隙），作为切分线；
    3) 以每个字实际的墨迹中心作为裁剪中心，块宽取一个格宽；
       字特别高时自动加高裁剪框（可略长于宽），保证整字完整。
这样即使原图中字距不均、整体上下偏移，也不会把字切掉。

传 align=False 可退回旧的「按高度等分」方式。

输入：{data_dir}/分列/{页:02d}_{列:02d}.png
输出：{data_dir}/分块/{页:02d}_{列:02d}_{块:02d}.png（块 1-N 从上到下）
"""
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent          # utils/
DEFAULT_DATA_DIR = BASE.parent / "欧阳询_醴泉铭"  # 数据根目录（可被 main.py 覆盖）

BLOCKS = 8
ALIGN = True        # 默认自适应对齐；False = 按高度等分
SEARCH = 0.45       # 切分线搜索范围（单位：一个字高），向上下各找这么多
PRIOR = 0.12        # 回中权重：越大越倾向于靠近等分线，越小越敢贴字缝
CROP_MARGIN = 0.06  # 字块四周留白（占块边长的比例）
MAX_H_RATIO = 1.5   # 裁剪框最大高宽比；超过说明该段混入了多个字/白斑，改用局部最密窗口
PROFILE_WIDTH = 320 # 计算墨迹曲线时把列缩到多宽（提速）


def imread_cn(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        p.write_bytes(buf.tobytes())
    return ok


def ink_profile(img, target_w=PROFILE_WIDTH):
    """返回 (纵向墨迹曲线, 墨迹掩膜, x缩放, y缩放)。

    墨迹 = 亮笔画，排除红色印章，并去掉宽于 5% 图像短边的大块白斑/白纸，
    避免印章和残损白斑干扰字缝定位。
    """
    H, W = img.shape[:2]
    sx = min(1.0, target_w / W)
    small = cv2.resize(img, (max(1, int(round(W * sx))),
                             max(1, int(round(H * sx)))),
                       interpolation=cv2.INTER_AREA)
    hs, ws = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, np.array([0, 60, 40]), np.array([12, 255, 255])) |
           cv2.inRange(hsv, np.array([170, 60, 40]), np.array([180, 255, 255])))
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((bw > 0) & (red == 0)).astype(np.uint8)

    k = max(9, int(round(min(hs, ws) * 0.05))) | 1   # 取奇数
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask[opened > 0] = 0            # 抹掉大面积白斑，只留细笔画

    p = mask.sum(axis=1).astype(np.float32)
    p = p / max(1, ws)              # 归一化到 0~1
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 1), sigmaX=0,
                         sigmaY=max(3, hs * 0.004)).ravel()
    return p, mask, ws / W, hs / H


def find_cuts(p, rows, search=SEARCH, prior=PRIOR):
    """在等分线附近寻找字缝，返回 rows+1 个切分位置（含首尾）。"""
    n = len(p)
    cell = n / rows
    cuts = [0]
    prev = 0
    for k in range(1, rows):
        e = k * cell
        lo = max(prev + 0.5 * cell, e - search * cell, 1)
        hi = min(e + search * cell, n - (rows - k) * 0.5 * cell - 1)
        if lo >= hi:
            y = max(int(round(e)), prev + 1)
        else:
            idx = np.arange(int(lo), int(hi))
            # 墨迹越少越好；离等分线越远惩罚越大
            score = p[idx] + prior * np.abs(idx - e) / cell
            y = int(idx[int(np.argmin(score))])
        cuts.append(y)
        prev = y
    cuts.append(n)
    return cuts


def ink_span(p, a, b, lo=0.02, hi=0.98):
    """一段内墨迹的纵向范围（去掉两端噪点，返回 lo%~hi% 分位）。

    该段无墨时返回 None。
    """
    seg = p[a:b]
    total = float(seg.sum())
    if total < 1e-6:
        return None
    cum = np.cumsum(seg) / total
    y0 = a + int(np.searchsorted(cum, lo))
    y1 = a + int(np.searchsorted(cum, hi))
    return float(y0), float(y1)


def align_crops(img, rows):
    """自适应计算每一块的裁剪框，返回 [(x1, y1, w, h), ...]。

    横向保持列内居中（与旧版一致）；
    纵向以字的墨迹中心为裁剪中心，边长默认等于一个格高；
    字特别高时自动加长裁剪框（最多 1.5 倍），确保整字完整。
    """
    H, W = img.shape[:2]
    side = int(round(min(W, H / rows)))
    side = max(1, min(side, W, H))
    margin = int(round(side * CROP_MARGIN))

    p, _mask, _sx, sy = ink_profile(img)
    cuts = find_cuts(p, rows)
    x1 = (W - side) // 2
    crops = []
    for b in range(rows):
        a, c = cuts[b], cuts[b + 1]
        max_h = int(round(side * MAX_H_RATIO))
        span = ink_span(p, a, c)
        if span is None:                       # 空白块
            cy = (a + c) / 2.0 / sy
            h = side
        else:
            y0, y1 = span[0] / sy, span[1] / sy    # 换回原图坐标
            if y1 - y0 > max_h:
                # 该段墨迹跨度过大（切分失败、混入两字或白斑）：
                # 改取段内墨量最集中的一字窗口，避免裁出细长条
                win = max(1, min(int(round(side * sy)), c - a))
                cs = np.concatenate(([0.0], np.cumsum(p[a:c])))
                sums = cs[win:] - cs[:-win]
                j = int(np.argmax(sums))
                cy = (a + j + win / 2.0) / sy
                h = side
            else:
                cy = (y0 + y1) / 2.0
                h = max(side, int(round(y1 - y0)) + 2 * margin)
                h = min(h, max_h)
        h = min(h, H)
        y1 = int(round(cy - h / 2))
        y1 = max(0, min(H - h, y1))
        crops.append((x1, y1, side, h))
    return crops


def fixed_crops(img, rows):
    """旧的等分方式：高度等分，横向居中。"""
    H, W = img.shape[:2]
    block_h = H / rows
    side = int(round(min(W, block_h)))
    x1 = int(round((W - side) / 2))
    crops = []
    for b in range(rows):
        y1 = int(round(b * block_h))
        y2 = int(round((b + 1) * block_h))
        crops.append((x1, y1, side, y2 - y1))
    return crops


def run(data_dir=DEFAULT_DATA_DIR, blocks=None, align=None):
    blocks = BLOCKS if blocks is None else int(blocks)
    align = ALIGN if align is None else bool(align)
    src = data_dir / "分列"
    out = data_dir / "分块"
    out.mkdir(exist_ok=True)

    files = sorted(src.glob("*.png"))  # 命名已两位补零，字典序即自然序
    mode = "自适应对齐" if align else "等分"
    print(f"共 {len(files)} 列，每列分 {blocks} 块（{mode}）-> {out}")
    total = 0
    for f in files:
        img = imread_cn(f)
        H, W = img.shape[:2]
        crops = align_crops(img, blocks) if align else fixed_crops(img, blocks)

        page, col = f.stem.split("_")  # 如 "01_01"
        for b, (x1, y1, w, h) in enumerate(crops):
            block = img[y1:y1 + h, x1:x1 + w]
            imwrite_cn(out / f"{page}_{col}_{b+1:02d}.png", block)
            total += 1

        print(f"  {f.stem}: {W}x{H} -> 每块 {crops[0][2]}x{crops[0][3]}px")

    print(f"完成，共 {total} 块 -> {out}")
    return out


def main():
    run(DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
