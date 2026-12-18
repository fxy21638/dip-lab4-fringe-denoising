# -*- coding: utf-8 -*-
"""v6.1 交付对比图：全部仅缩略/原像素裁剪，不改灰度。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from v6_data import ALL_INPUT_IDS, PAIRS, ROOT, load_input, load_pair

OUT = ROOT / "重做成果_v6"
RES = OUT / "结果"
FIN0 = RES / "最终交付" / "数据版"
FIN1 = RES / "最终交付" / "恢复版_数据版"
V2 = ROOT / "重做成果_v2" / "结果" / "最终交付" / "数据版"
ABL = OUT / "工作" / "恢复实验" / "同口径消融"
FIG = RES / "对比图"
FIG.mkdir(parents=True, exist_ok=True)
UNSEEN = ["01", "3", "ideal04", "ideal05"]  # 01/3完全外部；04/05为同学验证集
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def font(sz=18):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except OSError:
        return ImageFont.load_default()


def rgb_u8(a):
    return Image.fromarray(np.asarray(a, dtype=np.uint8)).convert("RGB")


def panel(image, label, w, h, fs=18):
    im = rgb_u8(image)
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    p = Image.new("RGB", (w, h + 28), (15, 15, 15))
    p.paste(im, ((w - im.width) // 2, 28 + (h - im.height) // 2))
    ImageDraw.Draw(p).text((6, 3), label, font=font(fs), fill=(255, 235, 70))
    return p


def sheet(items, cols, w, h, path, fs=18):
    rows = (len(items) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * (h + 28)), (15, 15, 15))
    for i, (img, label) in enumerate(items):
        out.paste(panel(img, label, w, h, fs), ((i % cols) * w, (i // cols) * (h + 28)))
    out.save(path); print("saved", path, out.size)


def main():
    # 1) 未参训4对：原图 / v2 / v6.1推荐 / 老师目标
    items = []
    for tag in UNSEEN:
        inp, tgt = load_pair(tag)
        p2 = np.asarray(Image.open(V2 / f"{tag}.png").convert("L"))
        pf = np.asarray(Image.open(FIN1 / f"{tag}.png").convert("L"))
        for name, arr in [("原图含噪", inp), ("v2旧交付", p2), ("v6.1恢复推荐", pf), ("老师目标", tgt)]:
            items.append((arr, f"{tag}  {name}"))
    sheet(items, 4, 500, 313, FIG / "01_未参训4对_原图_v2_v6.1恢复_老师目标.png")

    # 2) v6.1 推荐恢复版 17张总览（8bit，无显示拉伸）
    items = []
    for tag in ALL_INPUT_IDS:
        arr = np.asarray(Image.open(FIN1 / f"{tag}.png").convert("L"))
        items.append((arr, f"v6.1 恢复推荐  {tag}" + ("  [有老师目标]" if tag in PAIRS else "")))
    sheet(items, 4, 480, 300, FIG / "02_v6.1恢复版_17张总览.png")

    # 3) 难图核心 1:1（固定同坐标原像素裁剪，不缩放、不拉伸）
    crops = {"9": (599, 1248), "10": (560, 1152), "12": (530, 540), "5": (480, 880)}
    items = []
    for tag, (cy, cx) in crops.items():
        raw = load_input(tag)
        p2 = np.asarray(Image.open(V2 / f"{tag}.png").convert("L"))
        pf = np.asarray(Image.open(FIN1 / f"{tag}.png").convert("L"))
        r = 200
        for name, arr in [("原图", raw), ("v2旧", p2), ("v6.1恢复推荐", pf)]:
            items.append((arr[cy - r:cy + r, cx - r:cx + r], f"{tag}  {name}  (y={cy},x={cx},400²)"))
    sheet(items, 3, 400, 400, FIG / "03_关键难图核心_原图_v2_v6.1恢复_原像素裁剪.png")

    # 4) 同tile同权重的TTA消融（04/05验证）
    abl_names = [("clean_noTTA", "清洁no-TTA"), ("clean_5way", "清洁5路TTA"),
                 ("clean_8way", "完整8路D4-TTA"), ("clean_8way_usm04", "8路+USM0.4(v6.0)")]
    items = []
    for tag in ["ideal04", "ideal05"]:
        for key, name in abl_names:
            a = np.asarray(Image.open(ABL / f"{tag}_{key}.png").convert("L"))
            items.append((a, f"{tag}  {name}"))
    sheet(items, 4, 600, 375, FIG / "04_同口径消融_04_05_cleanTTA_USM.png")

    # 5) 无训练恢复前后 1:1（同坐标原像素）
    crops5 = {"ideal04": (600, 960), "01": (624, 896), "9": (599, 1248), "12": (530, 540)}
    items = []
    for tag, (cy, cx) in crops5.items():
        a = np.asarray(Image.open(FIN0 / f"{tag}.png").convert("L"))
        b = np.asarray(Image.open(FIN1 / f"{tag}.png").convert("L"))
        for name, arr in [("恢复前 v6.0", a), ("恢复后 v6.1", b)]:
            items.append((arr[cy - 300:cy + 300, cx - 300:cx + 300], f"{tag}  {name}  (600², 1:1)"))
    sheet(items, 2, 600, 600, FIG / "05_恢复前后_核心1比1_ideal04_01_9_12.png")


if __name__ == "__main__":
    main()
