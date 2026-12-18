# -*- coding: utf-8 -*-
"""同 tile 口径可复现消融：清洁 no-TTA → 清洁5路 → 完整D4 8路 → USM0.4。"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from v6_data import ROOT, load_input, load_pair
from v6_dncnn import ResidualDnCNN
from v6_infer import tile_infer_batched
from v6_eval import image_metrics

OUT = ROOT / "重做成果_v6"
WORK = OUT / "工作" / "恢复实验" / "同口径消融"
WORK.mkdir(parents=True, exist_ok=True)
FIVE_WAY = [(0, False), (0, True), (1, False), (2, False), (3, False)]  # 同学三个文件实际使用的5种


def u8(prob):
    return np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)


def main():
    torch.set_num_threads(16)
    model = ResidualDnCNN()
    model.load_state_dict(torch.load(OUT / "模型" / "classmate_v7_init.pth", map_location="cpu", weights_only=True)); model.eval()
    allrows = {}
    for tag in ["ideal04", "ideal05", "01", "3"]:
        _, tgt = load_pair(tag)
        x = load_input(tag).astype(np.float32) / 255.0
        t0 = time.time()
        no = np.clip(tile_infer_batched(model, x, tile=128, overlap=32, tta=False, batch=32), 0, 1)
        fiv = np.clip(tile_infer_batched(model, x, tile=128, overlap=32, tta=False, batch=32, transforms=FIVE_WAY), 0, 1)
        eight = np.clip(tile_infer_batched(model, x, tile=128, overlap=32, tta=True, batch=32), 0, 1)
        usm = np.clip(eight + 0.4 * (eight - gaussian_filter(eight, 1.0)), 0, 1)
        outputs = {"clean_noTTA": no, "clean_5way": fiv, "clean_8way": eight, "clean_8way_usm04": usm}
        rows = {}
        for name, prob in outputs.items():
            im = u8(prob); Image.fromarray(im).save(WORK / f"{tag}_{name}.png")
            rows[name] = image_metrics(im, tgt)
        allrows[tag] = rows
        print(tag, f"{time.time()-t0:.1f}s", {n: (round(r["psnr"], 4), round(r["ssim"], 4)) for n, r in rows.items()}, flush=True)
    res = OUT / "结果" / "消融_同口径.json"
    res.write_text(json.dumps(allrows, ensure_ascii=False, indent=2), encoding="utf-8")
    for scope, tags in [("val0405", ["ideal04", "ideal05"]), ("external0103", ["01", "3"]), ("all4", ["ideal04", "ideal05", "01", "3"])]:
        print("\n", scope)
        for name in ["clean_noTTA", "clean_5way", "clean_8way", "clean_8way_usm04"]:
            print(name, "PSNR", round(float(np.mean([allrows[t][name]["psnr"] for t in tags])), 4),
                  "SSIM", round(float(np.mean([allrows[t][name]["ssim"] for t in tags])), 5),
                  "gradcos", round(float(np.mean([allrows[t][name]["gradient_cosine"] for t in tags])), 5))


if __name__ == "__main__":
    main()
