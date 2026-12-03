# -*- coding: utf-8 -*-
"""
为每个分块确定「正确字」，并打标签，另存到 标签/ 文件夹。

核心：确定性对齐（不靠 OCR 判字）——
    原文.txt 的每一行 = 一页碑帖（4 列 × 8 行 = 32 格），按古籍【自右向左、列内自上而下】
    顺序填充。第 1 行（标题）+ 第 2 行（撰文）= 第 1 页；第 3~37 行 = 第 2~36 页。
    每页不足 32 字的部分即为空位（提行）。据此每个块名 {页}_{列}_{块} 能直接算出对应的原文字。

OCR 仅作辅助：识别出字与原文对照，标出「识别是否正确 / 是否漫漶 / 是否残损 / 是否印章」。

命名规则（标签 = 原文校正字，不是 OCR 字）：
    有字       : {页}_{列}_{块}_{校正字}.png
    空位（提行）: {页}_{列}_{块}_空.png
    含印章     : 末尾追加 _印

输入：{data_dir}/分块/*.png、{data_dir}/碑帖/原文.txt
输出：{data_dir}/标签/*.png + {data_dir}/标签/标签结果.csv
"""
import csv
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent          # utils/
DEFAULT_DATA_DIR = BASE.parent / "欧阳询_醴泉铭"  # 数据根目录（可被 main.py 覆盖）

MARGIN = 0.15          # 中央区域占每边比例（避开界格线）
COLS = 4               # 每页列数
ROWS = 8               # 每列字数
FADED_WHITE = 0.03     # 白占比 >= 此值且 OCR 读不出 → 漫漶
WHITE_DAMAGE = 0.40    # 白占比 >= 此值 → 残损白斑
SEAL_RED_RATIO = 0.02  # 红色像素占比 >= 此值 → 含印章


def imread_cn(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(p, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        p.write_bytes(buf.tobytes())
    return ok


def white_ratio(img_bgr):
    """中央区域白（亮）像素占比。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    H, W = bw.shape
    y0, y1 = int(H * MARGIN), int(H * (1 - MARGIN))
    x0, x1 = int(W * MARGIN), int(W * (1 - MARGIN))
    return float((bw[y0:y1, x0:x1] > 0).mean())


def red_ratio(img_bgr):
    """红色（朱砂印）像素占比。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
    return float((cv2.bitwise_or(m1, m2) > 0).mean())


def remove_seal(img_bgr):
    """把红色印章像素替换为石面黑。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
    out = img_bgr.copy()
    out[cv2.bitwise_or(m1, m2) > 0] = (0, 0, 0)
    return out


def make_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)


def recognize(ocr, img_bgr):
    """反相后 OCR 检测+识别，返回 (识别字, 置信度)。"""
    inv = 255 - img_bgr
    dt, _ = ocr.text_detector(inv)
    if dt is None or len(dt) == 0:
        return None, 0.0
    boxes = [np.asarray(b, dtype=np.float32) for b in dt]
    best = max(boxes, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(best.astype(np.int32))
    crop = inv[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return None, 0.0
    rec, _ = ocr.text_recognizer([crop])
    if rec and rec[0] and rec[0][0]:
        return rec[0][0], float(rec[0][1])
    return None, 0.0


def safe_text(text):
    if not text:
        return ""
    text = re.sub(r'[\\/:*?"<>|\s]', "", text)
    return text[:6] if text else ""


def build_mapping(txt_path):
    """把原文按「提行」规则填充到 4 列 × 8 行网格，返回 {(页,列,块): 字}。

    古籍排版：自右向左、列内自上而下。两类提行：
      - 换节（标题后、撰文结束后）：空出当前列剩余格，下一节顶格另起（空一列）。
      - 敬语提行（敕、皇帝、圣上等）：只空一格，敬语接下一格（空一格）。
    """
    lines = [re.sub(r"\s+", "", ln) for ln in txt_path.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    title = lines[0]            # 九成宫醴泉铭
    author = lines[1]           # 秘书监…奉敕撰
    main = "".join(lines[2:-1])   # 正文（序 + 铭，不含落款）
    colophon = lines[-1]          # 落款（署名，另起一节）

    # runs: (文本, 提行类型)  "section"=空一列 / "lift"=空一格
    runs = [(title, "section")]                        # 标题 → 换节
    idx = author.find("敕")
    runs.append((author[:idx], "lift"))                # 秘书监…奉 → 敬语提行（敕）
    runs.append((author[idx:], "section"))             # 敕撰 → 换节到正文

    # 正文：在敬语前拆行。敬语提行（空一格）；若敬语前是句末语气词（也/曰等），换节（空一列）
    points = set()
    for kw in ["皇帝", "圣上", "圣心", "明圣", "天子", "一人", "唯皇"]:
        for m in re.finditer(kw, main):
            points.add(m.start())
    for m in re.finditer(r"皇(?!帝)", main):  # 「唯皇抚运」的「皇」（敬语，空一格）
        points.add(m.start())
    for m in re.finditer(r"上(?=及中宫)", main):  # 「己亥上及中宫」的「上」（皇上）
        points.add(m.start())
    for m in re.finditer(r"我后(?=夕惕)", main):  # 「我后夕惕」的「我后」提行（「我后固怀撝挹」不提行）
        points.add(m.start())
    end_particles = set("也曰矣焉耳乎哉云")
    prev = 0
    for pos in sorted(points):
        if pos > prev:
            text = main[prev:pos]
            typ = "section" if (text and text[-1] in end_particles) else "lift"
            runs.append((text, typ))
        prev = pos
    runs.append((main[prev:], "section"))   # 铭末 → 换节（落款另起）
    idx2 = colophon.find("敕")
    runs.append((colophon[:idx2], "section"))   # 落款「奉」后换节，「敕」另起
    runs.append((colophon[idx2:], "lift"))       # 「敕书」

    mapping = {}
    page, col, row = 1, 1, 1
    for text, typ in runs:
        for ch in text:
            mapping[(page, col, row)] = ch
            row += 1
            if row > ROWS:
                row = 1
                col += 1
                if col > COLS:
                    col = 1
                    page += 1
        # 提行
        if typ == "section":
            # 空一列：跳到下一列顶格
            if row > 1:
                col += 1
                row = 1
                if col > COLS:
                    col = 1
                    page += 1
        else:
            # 空一格：留空一格，接下一格
            row += 1
            if row > ROWS:
                row = 1
                col += 1
                if col > COLS:
                    col = 1
                    page += 1
    return mapping


def block_char(mapping, stem):
    """块名 {页}_{列}_{块} → 对应原文字（无字返回空串）。"""
    p, c, b = map(int, stem.split("_"))
    return mapping.get((p, c, b), "")


def run(data_dir=DEFAULT_DATA_DIR):
    src = data_dir / "分块"
    txt = data_dir / "碑帖" / "原文.txt"
    out = data_dir / "标签"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    mapping = build_mapping(txt)
    blocks = sorted(src.glob("*.png"))
    total_chars = len(mapping)
    print(f"共 {len(blocks)} 块，原文 {total_chars} 字，空位 {len(blocks) - total_chars} 个")
    print("正在初始化 PaddleOCR...")
    ocr = make_ocr()

    rows = []
    counts = {"normal": 0, "faded": 0, "blank_damage": 0, "empty": 0, "seal": 0}

    for i, f in enumerate(blocks, 1):
        img = imread_cn(f)
        corrected = block_char(mapping, f.stem)   # 原文校正字
        ocr_text, conf = recognize(ocr, img)
        white = white_ratio(img)
        red = red_ratio(img)
        has_seal = red >= SEAL_RED_RATIO

        if not corrected:
            status = "empty"                       # 空位（提行）
        elif ocr_text == corrected:
            status = "normal"                      # OCR 识别正确
        elif ocr_text:
            status = "normal"                      # OCR 认错，但按原文校正了
        elif white >= WHITE_DAMAGE:
            status = "blank_damage"                # 残损白斑（字被盖）
        elif white >= FADED_WHITE:
            status = "faded"                       # 漫漶
        else:
            status = "blank_damage"                # 残损石面

        if has_seal:
            counts["seal"] += 1
            img = remove_seal(img)
        counts[status] += 1

        base = f.stem if not corrected else f"{f.stem}_{safe_text(corrected)}"
        if not corrected:
            base += "_空"
        if has_seal:
            base += "_印"
        dst = out / f"{base}.png"
        imwrite_cn(dst, img) if has_seal else shutil.copy2(str(f), str(dst))

        rows.append([f.stem, ocr_text or "", corrected, f"{conf:.2f}", status, f"{white:.3f}", "印" if has_seal else ""])
        if i % 100 == 0:
            print(f"  已处理 {i}/{len(blocks)}")

    csv_path = out / "标签结果.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["块名", "OCR识别字", "校正字", "置信度", "状态", "白占比", "含印"])
        w.writerows(rows)

    print(f"完成：normal {counts['normal']}，faded {counts['faded']}，"
          f"blank_damage {counts['blank_damage']}，empty {counts['empty']}，含印 {counts['seal']}")
    print(f"结果表 -> {csv_path}")
    return out


def main():
    run(DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
