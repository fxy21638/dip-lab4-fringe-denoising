# -*- coding: utf-8 -*-
"""v6.1 无训练恢复：轻度全变分连续规整 → 轻度再锐化（仅处理已推理输出）。"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_tv_chambolle

from v6_data import ALL_INPUT_IDS, ROOT


def restore_u8(a, tv_weight: float = 0.08, resharpen: float = 0.8,
               usm_sigma: float = 1.0, max_iter: int = 250) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint8)
    if a.ndim != 2:
        raise ValueError("restore_u8 需要 HxW 灰度 8bit 图")
    if tv_weight == 0.0 and resharpen == 0.0:
        return a.copy()
    f = a.astype(np.float32) / 255.0
    if tv_weight > 0:
        f = denoise_tv_chambolle(f, weight=tv_weight, channel_axis=None, max_num_iter=max_iter).astype(np.float32)
    if resharpen > 0:
        f = np.clip(f + resharpen * (f - gaussian_filter(f, usm_sigma)), 0.0, 1.0)
    return np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=str(ROOT / "重做成果_v6" / "结果" / "最终交付" / "数据版"))
    ap.add_argument("--out-dir", default=str(ROOT / "重做成果_v6" / "结果" / "最终交付" / "恢复版_数据版"))
    ap.add_argument("--tv-weight", type=float, default=0.08)
    ap.add_argument("--resharpen", type=float, default=0.8)
    ap.add_argument("--usm-sigma", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=250)
    args = ap.parse_args()
    src, dst = Path(args.in_dir), Path(args.out_dir); dst.mkdir(parents=True, exist_ok=True)
    for tag in ALL_INPUT_IDS:
        a = np.asarray(Image.open(src / f"{tag}.png").convert("L"), dtype=np.uint8)
        u = restore_u8(a, args.tv_weight, args.resharpen, args.usm_sigma, args.max_iter)
        Image.fromarray(u).save(dst / f"{tag}.png")
        print(tag, u.shape, int(u.min()), int(u.max()), round(float(u.mean()), 1), round(float(u.std()), 1), flush=True)


if __name__ == "__main__":
    main()
