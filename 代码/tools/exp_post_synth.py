# -*- coding: utf-8 -*-
"""合成数据上量化后处理的代价：WFF 输出 -> post，看 PSNR 增益是正还是负。

用 period_px=16 的密集条纹 + 白噪声，SNR 与真实 01 相当（σ/b≈2.4）。
"""
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
sys.path.insert(0, os.path.join(ROOT, "代码", "tools"))

from common.synth import make_pair  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "代码", "传统方法"))
from wff import wff_filter  # noqa: E402
from post_coherent import coherent_post  # noqa: E402


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 255) - b) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))


for period in (16, 30, 50):
    clean, noisy, meta = make_pair(H=320, W=384, period_px=period, noise="uniform",
                                   seed=3 + period, clip_frac=0.0)
    clean = clean.astype(np.float64)
    noisy_f = noisy.astype(np.float64)
    out = wff_filter(noisy_f, sigma_factor=4.0, power=8, thresh=0.0)
    post, coh, th = coherent_post(out, sigma_along=10.0, sigma_iso=8.0,
                                  coh_lo=0.45, coh_hi=0.85)
    print("period %2d  σ_noise %.1f  PSNR wff %.2f  post %.2f  (%+.2f dB)  coh p50 %.2f"
          % (period, (noisy_f - clean).std(), psnr(out, clean), psnr(post, clean),
             psnr(post, clean) - psnr(out, clean), np.median(coh)))
