# -*- coding: utf-8 -*-
"""噪声空间结构（改进版）：用差分散差 variogram 代替高通自相关，避免测量滤波污染。

对 k 步差分 D(k)=E[(a(i+k)-a(i))²]/2：
  纯白噪声 → D(k) 对 k 恒定 = σ²；
  相关噪声（相关长度 L）→ D(k) 从 D(1) 单调升到 2σ² 后饱和；
  平滑信号（条纹梯度）→ D(k) 随 k 单调升，但量级远小于 σ²（01 上可忽略）。
再取 01（条纹几乎被噪声淹没，近似纯噪声场）看未高通的原谱形状。
"""
import os, sys
import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像")


def load(n, folder="待处理图像"):
    return np.asarray(Image.open(os.path.join(BASE, folder, n + ".bmp")).convert("L"), np.float64)


def vario(a, kmax=10):
    dy, dx = [], []
    for k in range(1, kmax + 1):
        dx.append(float(((a[:, k:] - a[:, :-k]) ** 2).mean() / 2))
        dy.append(float(((a[k:, :] - a[:-k, :]) ** 2).mean() / 2))
    return np.asarray(dy), np.asarray(dx)


print("variogram（对 k 恒定=白；上升=相关）  [单位: 灰度²]")
for n, folder in (("01", "待处理图像"), ("2", "待处理图像"), ("5", "待处理图像"),
                  ("9", "待处理图像"), ("12", "待处理图像"), ("00", "理想去噪效果"),
                  ("01-1", "理想去噪效果")):
    a = load(n, folder)
    vy, vx = vario(a)
    print(f"{n:6s} y: " + " ".join(f"{v:7.1f}" for v in vy))
    print(f"{'':6s} x: " + " ".join(f"{v:7.1f}" for v in vx))

# 01 的未高通径向谱（条纹可忽略 → 近似噪声谱）
a = load("01")
H, W = a.shape
p = a[H // 2 - 256:H // 2 + 256, W // 2 - 256:W // 2 + 256]
p = p - p.mean()
win = np.outer(np.hanning(512), np.hanning(512))
P = np.abs(np.fft.fftshift(np.fft.fft2(p * win)) ** 2)
fy = np.fft.fftshift(np.fft.fftfreq(512))
FX, FY = np.meshgrid(fy, fy)
R = np.hypot(FX, FY)
print("\n01 未高通径向谱（r=1..16，×512 表示 1/512 cyc/px 单位，白噪声应≈平的）")
prof = [float(P[(R >= r / 512) & (R < (r + 1) / 512)].mean()) for r in range(1, 17)]
print(" ".join(f"{v/max(prof[0],1e-9):6.2f}" for v in prof))
