# -*- coding: utf-8 -*-
"""汇总 v6 最终交付：对 8 对真实目标的全图/中心800指标 + 17张无参考统计。"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from v6_data import ALL_INPUT_IDS, PAIRS, ROOT, load_input, load_pair
from v6_eval import image_metrics

OUT = ROOT / "重做成果_v6"
FINAL0 = OUT / "结果" / "最终交付" / "数据版"
FINAL1 = OUT / "结果" / "最终交付" / "恢复版_数据版"
V2 = ROOT / "重做成果_v2" / "结果" / "最终交付" / "数据版"
RES = OUT / "结果"
UNSEEN = {"01", "3", "ideal04", "ideal05"}  # v7 训练只用 ideal00-03；04/05用于其验证选模，01/3完全外部
EXTERNAL = {"01", "3"}


def read_u8(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def center_metrics(pred, target, half=400):
    h, w = target.shape
    y0, x0 = h // 2 - half, w // 2 - half
    p = pred[y0:y0 + 2 * half, x0:x0 + 2 * half]
    t = target[y0:y0 + 2 * half, x0:x0 + 2 * half]
    return image_metrics(p, t)


def main():
    rows = []
    for pid in PAIRS:
        inp, tgt = load_pair(pid)
        methods = {
            "输入原图": inp,
            "高斯σ4.5（下界）": np.clip(np.rint(gaussian_filter(inp.astype(np.float32), 4.5)), 0, 255).astype(np.uint8),
        }
        p2 = V2 / f"{pid}.png"
        if p2.exists():
            methods["v2旧交付"] = read_u8(p2)
        fin = FINAL0 / f"{pid}.png"
        if fin.exists():
            methods["v6.0（恢复前）"] = read_u8(fin)
        fin1 = FINAL1 / f"{pid}.png"
        if fin1.exists():
            methods["v6.1（推荐恢复版）"] = read_u8(fin1)
        for name, arr in methods.items():
            m = image_metrics(arr, tgt)
            c = center_metrics(arr, tgt)
            split = "完全外部未见" if pid in EXTERNAL else ("同学验证集未训练" if pid in UNSEEN else "同学v7训练见过")
            rows.append(dict(tag=pid, split=split, method=name,
                             **{k: m[k] for k in ("psnr", "ssim", "gradient_cosine", "gradient_ratio", "band_energy")},
                             center_psnr=c["psnr"], center_ssim=c["ssim"],
                             center_gradient_cosine=c["gradient_cosine"], center_gradient_ratio=c["gradient_ratio"]))
    path = RES / "指标表_8对_对老师目标.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)

    # 17 张无参考统计（只用于监控，不冒充有参考质量）
    ref_rows = []
    for tag in ALL_INPUT_IDS:
        raw = load_input(tag).astype(np.float32)
        p0, p1 = FINAL0 / f"{tag}.png", FINAL1 / f"{tag}.png"
        if not p0.exists() or not p1.exists():
            print("MISSING", tag); continue
        a0 = read_u8(p0).astype(np.float32); a1 = read_u8(p1).astype(np.float32)
        assert a0.shape == raw.shape == a1.shape, (tag, a0.shape, raw.shape, a1.shape)
        cs = lambda z: float(np.mean([(z[:256, :256] - gaussian_filter(z[:256, :256], 1.2)).std(),
                                      (z[:256, -256:] - gaussian_filter(z[:256, -256:], 1.2)).std(),
                                      (z[-256:, :256] - gaussian_filter(z[-256:, :256], 1.2)).std(),
                                      (z[-256:, -256:] - gaussian_filter(z[-256:, -256:], 1.2)).std()]))
        ref_rows.append(dict(tag=tag, has_teacher_target=(tag in PAIRS), w=raw.shape[1], h=raw.shape[0],
                             raw_mean=round(float(raw.mean()), 2), raw_std=round(float(raw.std()), 2),
                             v6_0_mean=round(float(a0.mean()), 2), v6_0_std=round(float(a0.std()), 2),
                             v6_1_mean=round(float(a1.mean()), 2), v6_1_std=round(float(a1.std()), 2),
                             raw_hf_std=round(float((raw - gaussian_filter(raw, 1.2)).std()), 2),
                             v6_0_hf_std=round(float((a0 - gaussian_filter(a0, 1.2)).std()), 2),
                             v6_1_hf_std=round(float((a1 - gaussian_filter(a1, 1.2)).std()), 2),
                             raw_corner_hf_std=round(cs(raw), 2), v6_0_corner_hf_std=round(cs(a0), 2), v6_1_corner_hf_std=round(cs(a1), 2)))
    refpath = RES / "指标表_17张_无参考与形状核验.csv"
    with refpath.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ref_rows[0])); wr.writeheader(); wr.writerows(ref_rows)

    # 汇总：完全外部2对、未参训4对（含同学验证集）、全部8对
    summary = {}
    for scope, keep in [("完全外部未见2对", EXTERNAL), ("未参训4对_含验证", UNSEEN), ("全部8对", set(PAIRS))]:
        summary[scope] = {}
        for name in ["输入原图", "高斯σ4.5（下界）", "v2旧交付", "v6.0（恢复前）", "v6.1（推荐恢复版）"]:
            sub = [r for r in rows if r["method"] == name and r["tag"] in keep]
            if sub:
                summary[scope][name] = {k: round(float(np.mean([r[k] for r in sub])), 5)
                                        for k in ("psnr", "ssim", "gradient_cosine", "gradient_ratio", "center_psnr", "center_ssim", "center_gradient_cosine")}
    (RES / "指标汇总.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", path, refpath)


if __name__ == "__main__":
    main()
