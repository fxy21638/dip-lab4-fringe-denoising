# -*- coding: utf-8 -*-
"""Coherence-Enhancing Diffusion (CED) 用于条纹去噪。

文献：Wang, Kemao, Gao, Lin, Seah, "Fringe pattern denoising using
coherence-enhancing diffusion", 2009.

核心：扩散张量由**正则化的结构张量**给出
    J_ρ = K_ρ * (∇f_σ ∇f_σ^T)
    特征向量 v1 = 梯度主方向（跨条纹），v2 = 相干方向（沿条纹）
    D = α·v1v1ᵀ + β·v2v2ᵀ,   β >> α（沿条纹扩散强、跨条纹弱）
迭代：  f ← f + Δt·div(D∇f)

与"逐像素各向异性高斯"的关键差别：方向场经过 K_ρ 平滑，
所以扩散在空间上是**连贯**的，不会逐像素乱选方向 → 不产生斑块。
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def ced(f, iters=30, dt=0.2, sigma=1.0, rho=6.0, alpha=0.001, beta=1.0,
        coherence_scaled=True, C=1.0):
    """返回扩散后的图像。

    f      : 已去背景的条纹项（float）
    iters  : 迭代次数
    dt     : 步长（二维显式格式要求 dt*beta <= 0.25）
    sigma  : 计算张量前的预平滑
    rho    : 结构张量的空间正则化尺度（**这个是关键**）
    alpha  : 跨条纹方向扩散系数（小 → 保边）
    beta   : 沿条纹方向扩散系数（大 → 强平滑）
    """
    u = f.astype(np.float64).copy()
    for _ in range(iters):
        us = gaussian_filter(u, sigma)
        gx = np.gradient(us, axis=1)
        gy = np.gradient(us, axis=0)
        Jxx = gaussian_filter(gx * gx, rho)
        Jyy = gaussian_filter(gy * gy, rho)
        Jxy = gaussian_filter(gx * gy, rho)

        tmp = np.sqrt(np.maximum((Jxx - Jyy) ** 2 + 4 * Jxy ** 2, 0))
        mu1 = 0.5 * (Jxx + Jyy + tmp)          # 大特征值（跨条纹方向）
        theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)
        v1x, v1y = np.cos(theta), np.sin(theta)   # 跨条纹
        v2x, v2y = -v1y, v1x                      # 沿条纹

        if coherence_scaled:
            # Weickert 的相干增强形式：跨向扩散随相干度增大而减小
            a = alpha + (1.0 - alpha) * np.exp(
                -C / np.maximum(mu1, 1e-12) ** 1.0)
        else:
            a = alpha * np.ones_like(u)

        Dxx = a * v1x ** 2 + beta * v2x ** 2
        Dyy = a * v1y ** 2 + beta * v2y ** 2
        Dxy = a * v1x * v1y + beta * v2x * v2y

        ux = np.gradient(u, axis=1)
        uy = np.gradient(u, axis=0)
        fx = Dxx * ux + Dxy * uy
        fy = Dxy * ux + Dyy * uy
        div = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)
        u = u + dt * div
    return u


if __name__ == "__main__":
    import os
    import time
    from PIL import Image
    from scipy.ndimage import median_filter, uniform_filter

    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")

    def load(p):
        return np.asarray(Image.open(p).convert("L"), dtype=np.float64)

    for name, folder in (("00", "理想去噪效果"), ("10", "待处理图像")):
        raw = load(os.path.join(BASE, folder, name + ".bmp"))
        med = median_filter(raw, size=3)
        med = uniform_filter(med, size=9)
        bg = gaussian_filter(med, 30.0)
        m = med - bg
        for iters in (10, 30, 60):
            t0 = time.time()
            out = ced(m, iters=iters, dt=0.2, sigma=1.0, rho=6.0, alpha=0.001, beta=1.0)
            print(f"{name} CED iters={iters:3d}: {time.time()-t0:5.1f}s  "
                  f"out.std={out.std():6.2f}  bg.std={out[60:360,60:360].std():5.2f}")

