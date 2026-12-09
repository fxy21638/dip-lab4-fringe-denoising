# -*- coding: utf-8 -*-
"""v2 流程：噪声分型 → 自动参数 → 前置级 → WFF，输出到 结果_v2/。

先做一次合成自检（预测参数 vs 扫描最优），再对 17 张真实图跑。
所有参数来自 代码/tools/calib_thresh.py 的合成标定，真实图不参与调参。
"""
import os, sys, csv, time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "代码"))
from common.io_preprocess import list_bmps, write_bmp
from common.metrics import nr_report, bandpass
from 传统方法.wff import wff_filter, wff_denoise
from prefilter.auto_params import estimate_params, prefilter_for
from prefilter.adaptive_prefilter import iso_lowpass, impulse_guard

BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")
OUTV2 = os.path.join(ROOT, "结果_v2")
PER = (12, 18, 26, 36, 50, 70)


# ---------------- 合成自检 ----------------
def synth_selfcheck():
    H = W = 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.hypot(yy - H / 2, xx - W / 2)
    th = np.arctan2(yy - H / 2, xx - W / 2)
    phase = (2 * np.pi / 0.12) * np.log1p(0.018 * r) + th
    rng = np.random.default_rng(11)

    def pink():
        F = np.fft.fft2(rng.normal(size=(H, W)))
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.fftfreq(W)[None, :]
        f = np.hypot(fy, fx)
        f[0, 0] = 1.0
        F *= f ** (-1.0)
        F[0, 0] = 0.0
        return np.real(np.fft.ifft2(F))

    def for_psnr(a, b):
        return float(10 * np.log10(255.0 ** 2 / max(((a - b) ** 2).mean(), 1e-12)))

    print("合成自检：预测参数 vs 扫描最优")
    print(f"{'case':16s}{'σ/b(预测)':>10}{'sf':>5}{'p':>4}{'τ':>5}{'预测PSNR':>10}{'最优PSNR':>10}{'最优τ':>7}")
    for tag, amp, sig, kind in (("white σ62", 110.0, 62.0, "white"),
                                ("colored σ90", 110.0, 90.0, "colored"),
                                ("colored σ45", 140.0, 45.0, "colored")):
        clean = 60 + amp * (0.5 + 0.5 * np.cos(phase))
        if kind == "white":
            noise = rng.normal(0, sig, (H, W))
        else:
            noise = pink()
            # 标定到 0.15–0.20 环
            size = H
            p = noise - noise.mean()
            P = np.abs(np.fft.fft2(p)) ** 2 / (size * size)
            fy = np.fft.fftfreq(size)
            FX, FY = np.meshgrid(fy, fy)
            R = np.hypot(FX, FY)
            s = float(np.sqrt(np.median(P[(R >= 0.15) & (R < 0.20)])))
            noise *= sig / s
        noisy = np.clip(clean + noise, 0, 255)
        pr = estimate_params(noisy, wff_filter, PER)
        pre = prefilter_for(pr["type"], noisy)
        out = wff_denoise(pre, bg_radius=61, periods=PER, n_orient=8,
                          sigma_factor=pr["sigma_factor"], power=pr["power"], thresh=pr["thresh"])
        ps = for_psnr(out, clean)
        best = (-1e9, None)
        for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
            o2 = wff_denoise(pre, bg_radius=61, periods=PER, n_orient=8,
                             sigma_factor=pr["sigma_factor"], power=pr["power"], thresh=t)
            v = for_psnr(o2, clean)
            if v > best[0]:
                best = (v, t)
        print(f"{tag:16s}{pr['ratio']:10.2f}{pr['sigma_factor']:5.0f}{pr['power']:4.0f}"
              f"{pr['thresh']:5.1f}{ps:10.2f}{best[0]:10.2f}{best[1]:7.1f}")


# ---------------- 真实图 ----------------
def run_real():
    os.makedirs(os.path.join(OUTV2, "wff"), exist_ok=True)
    rows = []
    for folder, tag in ((os.path.join(BASE, "待处理图像"), "task"),
                        (os.path.join(BASE, "理想去噪效果"), "ideal")):
        for fn in list_bmps(folder):
            p = os.path.join(folder, fn) if not os.path.isabs(fn) else fn
            name = os.path.splitext(os.path.basename(p))[0]
            if name.endswith("-1"):
                continue
            a = np.asarray(Image.open(p).convert("L"), np.float64)
            t0 = time.time()
            pr = estimate_params(a, wff_filter, PER)
            pre = prefilter_for(pr["type"], a)
            out = wff_denoise(pre, bg_radius=61, periods=PER, n_orient=8,
                              sigma_factor=pr["sigma_factor"], power=pr["power"], thresh=pr["thresh"])
            dt = time.time() - t0
            dst = os.path.join(OUTV2, "wff", f"{tag}_{name}_wff.bmp")
            write_bmp(dst, out)
            r = nr_report(out)
            rows.append(dict(file=name, tag=tag, method="wff_v2", type=pr["type"],
                             sigma_ref=round(pr["sigma_ref"], 2), b_est=round(pr["b_est"], 2),
                             ratio=round(pr["ratio"], 2), sf=pr["sigma_factor"],
                             power=pr["power"], thresh=pr["thresh"],
                             sigma_white=r["sigma_white"], V=r["V"],
                             artifact_density=r["artifact_density"], time_s=round(dt, 1)))
            print(f"  {tag}/{name:4s} {pr['type']:7s} σ/b={pr['ratio']:5.2f} "
                  f"sf={pr['sigma_factor']:.0f} p={pr['power']:.0f} τ={pr['thresh']:.1f} "
                  f"σ白={r['sigma_white']:6.2f} V={r['V']:.3f} art={r['artifact_density']:.5f} {dt:5.1f}s")
    with open(os.path.join(OUTV2, "参数与指标.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.join(OUTV2, '参数与指标.csv')}")


if __name__ == "__main__":
    synth_selfcheck()
    print()
    run_real()
