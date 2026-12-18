# -*- coding: utf-8 -*-
"""探索：仅沿等亮度线切向平滑，检验能否规整边界而不抹环带。"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

ROOT = Path(r"D:\05-个人数据\知识库\100-课程\数字图像处理\实验四")
sys.path.insert(0, str(ROOT / "重做成果_v6" / "代码"))
from v6_data import load_pair
from v6_eval import image_metrics

OUT = ROOT / "重做成果_v6" / "结果" / "最终交付" / "数据版"
WORK = ROOT / "重做成果_v6" / "工作" / "恢复实验"


def tangent_field(f, sd=1.2, si=4.0):
    g = gaussian_filter(f.astype(np.float32), sd)
    gy, gx = np.gradient(g)
    jxx = gaussian_filter(gx * gx, si); jyy = gaussian_filter(gy * gy, si); jxy = gaussian_filter(gx * gy, si)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # normal/gradient direction
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy) / (jxx + jyy + 1e-9)
    return (theta + np.pi / 2).astype(np.float32), coh.astype(np.float32)  # tangent


def oriented_smooth(f, sigma_t=2.0, sigma_n=0.4, p=4.0, n=16, alpha_pow=1.0, si=4.0, sd=1.2):
    f = f.astype(np.float32)
    h, w = f.shape
    pad = int(np.ceil(3.5 * max(sigma_t, sigma_n))) + 2
    xp = np.pad(f, ((pad, pad), (pad, pad)), mode="reflect")
    hp, wp = xp.shape
    ky = np.fft.fftfreq(hp).astype(np.float32)[:, None]
    kx = np.fft.rfftfreq(wp).astype(np.float32)[None, :]
    F = np.fft.rfft2(xp)
    theta, coh = tangent_field(f, sd=sd, si=si)
    theta = np.pad(theta, ((pad, pad), (pad, pad)), mode="reflect")
    coh = np.pad(coh, ((pad, pad), (pad, pad)), mode="reflect")
    acc = np.zeros((hp, wp), np.float32); wsum = np.zeros((hp, wp), np.float32)
    for k in range(n):
        phi = np.pi * k / n; ct, st = np.cos(phi), np.sin(phi)
        kt = kx * ct + ky * st
        kn = -kx * st + ky * ct
        Hk = np.exp(-2.0 * np.pi ** 2 * (sigma_t ** 2 * kt * kt + sigma_n ** 2 * kn * kn))
        fk = np.fft.irfft2(F * Hk, s=(hp, wp)).astype(np.float32)
        wk = (0.5 * (1.0 + np.cos(2.0 * (phi - theta)))) ** p
        acc += wk * fk; wsum += wk
    aniso = (acc / (wsum + 1e-9))[pad:pad + h, pad:pad + w]
    alpha = np.clip(coh[pad:pad + h, pad:pad + w], 0, 1) ** alpha_pow
    return (f + alpha * (aniso - f)).astype(np.float32)


def main():
    configs = [
        dict(sigma_t=1.5, sigma_n=0.35, p=4, alpha_pow=1.0),
        dict(sigma_t=2.2, sigma_n=0.35, p=4, alpha_pow=1.0),
        dict(sigma_t=2.2, sigma_n=0.55, p=4, alpha_pow=1.0),
        dict(sigma_t=3.0, sigma_n=0.6, p=4, alpha_pow=1.0),
        dict(sigma_t=2.2, sigma_n=0.35, p=4, alpha_pow=0.5),
        dict(sigma_t=2.2, sigma_n=0.55, p=2, alpha_pow=1.0),
        dict(sigma_t=1.8, sigma_n=0.25, p=2, alpha_pow=1.0),
    ]
    for tag in ["ideal04", "ideal05", "01", "3"]:
        _, tgt = load_pair(tag)
        a = np.asarray(Image.open(OUT / f"{tag}.png").convert("L"), np.float32) / 255.0
        print("\n###", tag)
        for cfg in configs:
            t = time.time(); u = oriented_smooth(a, **cfg); dt = time.time() - t
            m = image_metrics(np.clip(np.rint(u * 255), 0, 255).astype(np.uint8), tgt)
            print(f"{cfg} time={dt:.1f}s PSNR={m['psnr']:.3f} SSIM={m['ssim']:.4f} cos={m['gradient_cosine']:.4f} ratio={m['gradient_ratio']:.4f} band={m['band_energy']:.1f}", flush=True)
            if tag in ("ideal04", "3") and cfg in (configs[1], configs[5]):
                np.save(WORK / f"aniso_{tag}_{cfg['sigma_t']}_{cfg['sigma_n']}_{cfg['p']}.npy", u.astype(np.float32))


if __name__ == "__main__":
    main()
