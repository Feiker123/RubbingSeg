# -*- coding: utf-8 -*-
"""
在「分块」结果的基础上，自动识别并去除空白字块（没有字的块）。

判定思路（逐级过滤，先粗后细）：
    1) 细笔画结构：对块内区域做顶帽 + 黑帽（核大小随块尺寸自适应），
       白字、黑字都算；笔画占比太低 → 可疑空白。
    2) 局部纹理：9×9 局部标准差，石面/纸面平整、没有字迹起伏 → 可疑空白。
    3) OCR 文本检测：只有前两步都判定「可疑」的块，才跑 PaddleOCR 检测器；
       检出足够大的文本框 → 认为有字，保留。
       这一步专门保护「一」「人」这类笔画极少、但确实是字的块。
    印章块（红色占比高）默认保留，可传 remove_seals=True 一并去除。

判断为空白后，默认把图片「移动」到 {data_dir}/空白/（不删除，可找回），
并把判定依据写入 空白/空白块清单.csv；传 delete=True 则直接删除。

输入：{data_dir}/分块/*.png
输出：{data_dir}/空白/*.png（空白块） + 空白/空白块清单.csv
"""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent          # utils/
DEFAULT_DATA_DIR = BASE.parent / "欧阳询_醴泉铭"  # 数据根目录（可被 main.py 覆盖）

MARGIN = 0.08            # 统计时向内收缩的比例（避开界格线、块边缘）
STD_MAX = 0.030          # 局部纹理 < 此值 → 平整（可疑空白）
INK_MAX = 0.075          # 细笔画占比 < 此值 → 几乎无笔画（可疑空白）
SEAL_RED_MIN = 0.05      # 红色像素占比 ≥ 此值 → 含印章
SEAL_ONLY_INK_MAX = 0.05 # 红色之外几乎没有亮笔画 → 只有印章、没有字
TEXT_AREA_MIN = 0.02     # OCR 文本框面积占整块 ≥ 此值 → 有字
CV_STD_MAX = 0.012       # 不用 OCR 时的保守阈值（避免误删「一」「人」等）
CV_INK_MAX = 0.030


def imread_cn(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def red_mask(img_bgr):
    """朱砂印（红色）像素掩膜。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 60, 40]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 60, 40]), np.array([180, 255, 255]))
    return cv2.bitwise_or(m1, m2)


def block_features(img_bgr):
    """返回 (局部纹理 lstd, 细笔画占比 ink, 红色占比 red, 非红亮像素占比 nink)。"""
    H, W = img_bgr.shape[:2]
    m = int(round(min(H, W) * MARGIN))
    if m * 2 >= min(H, W):
        m = 0
    img = img_bgr[m:H - m, m:W - m]
    red = red_mask(img)
    red_ratio = float((red > 0).mean())

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 不为印章的亮像素（白字、白纸），用于区分「只有印章」的块
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    nink_ratio = float(((bw > 0) & (red == 0)).mean())
    # 印章是红色内容，先抹掉，避免把印章纹样当成笔画
    if red.any():
        gray = cv2.inpaint(gray, cv2.dilate(red, np.ones((5, 5), np.uint8)),
                           3, cv2.INPAINT_TELEA)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)

    # 局部纹理：9×9 窗口标准差均值
    f = smooth.astype(np.float32)
    mu = cv2.blur(f, (9, 9))
    mu2 = cv2.blur(f * f, (9, 9))
    lstd = float(np.sqrt(np.maximum(mu2 - mu * mu, 0)).mean() / 255.0)

    # 细笔画：顶帽抓亮笔画、黑帽抓暗笔画，核大于笔画宽度
    k = max(9, int(round(min(smooth.shape) * 0.05)))
    k += (k + 1) % 2          # 保证奇数
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, ker)
    black = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, ker)
    thin = cv2.GaussianBlur(np.maximum(top, black), (5, 5), 0)
    ink = float((thin > 30).mean())
    return lstd, ink, red_ratio, nink_ratio


def make_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)


def text_area_ratio(ocr, img_bgr):
    """OCR 检测器给出的最大文本框面积 / 整块面积；没有文本框返回 0。"""
    H, W = img_bgr.shape[:2]
    boxes, _ = ocr.text_detector(255 - img_bgr)   # 反相后送检测器（字变深色）
    if boxes is None or len(boxes) == 0:
        return 0.0
    best = max(cv2.contourArea(np.asarray(b, dtype=np.float32)) for b in boxes)
    return float(best / (H * W))


def run(data_dir=DEFAULT_DATA_DIR, remove_seals=False, delete=False,
        dry_run=False, use_ocr=True):
    src = data_dir / "分块"
    out = data_dir / "空白"
    out.mkdir(exist_ok=True)
    files = sorted(src.glob("*.png"))
    if not files:
        print(f"没有找到分块图片：{src}")
        return out

    print(f"共 {len(files)} 块，正在检测空白块 -> {out}")
    ocr = make_ocr() if use_ocr else None
    if ocr is not None:
        print("PaddleOCR 已就绪")

    rows = []
    n_blank = 0
    for i, f in enumerate(files, 1):
        img = imread_cn(f)
        lstd, ink, red, nink = block_features(img)

        flat = (lstd < STD_MAX and ink < INK_MAX)
        reason = ""
        blank = False
        text_area = 0.0

        if not flat:
            reason = "有笔画/纹理"
        elif remove_seals and red >= SEAL_RED_MIN and nink < SEAL_ONLY_INK_MAX:
            blank = True                                   # 只有印章、没有字
            reason = "仅印章"
        elif red >= SEAL_RED_MIN and not remove_seals:
            reason = "含印章（默认保留）"
        else:
            if ocr is not None:
                text_area = text_area_ratio(ocr, img)
                blank = text_area < TEXT_AREA_MIN
                reason = "无文字框" if blank else "检出文字"
            else:
                blank = (lstd < CV_STD_MAX and ink < CV_INK_MAX)
                reason = "平整无笔画（未用OCR）" if blank else "疑似细笔画字"

        if blank:
            n_blank += 1
            rows.append([f.stem, f"{text_area:.4f}", f"{lstd:.3f}",
                         f"{ink:.3f}", f"{red:.3f}", f"{nink:.3f}", reason])
            dst = out / f.name
            if dry_run:
                pass
            elif delete:
                f.unlink()
            else:
                if dst.exists():
                    dst.unlink()
                shutil.move(str(f), str(dst))

        if i % 100 == 0:
            print(f"  已检测 {i}/{len(files)}，空白 {n_blank}")

    csv_path = out / "空白块清单.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["块名", "OCR文字框面积占比", "局部纹理", "细笔画占比",
                    "红色占比", "非红亮像素占比", "判定依据"])
        w.writerows(rows)

    action = "试运行，未改动文件" if dry_run else ("已删除" if delete else "已移动到 空白/")
    print(f"完成：共 {len(files)} 块，空白 {n_blank} 块（{action}）")
    print(f"清单 -> {csv_path}")
    return out


def main():
    run(DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
