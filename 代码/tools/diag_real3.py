# -*- coding: utf-8 -*-
"""诊断3：参考图到底是不是"中值滤波"的产物？带内结构一致性对照。

若 参考 ≈ median11(输入)，则 bandpass_ncc(median11, 参考) 应显著高于
bandpass_ncc(wff, 参考)。二者接近说明 WFF 的结构保真度已与参考同档。
"""
import sys, os, time
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "传统方法"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.io_preprocess import read_bmp, normalize
from common.metrics import bandpass, bandpass_ncc
from wff import wff_filter

B = os.path.join(os.path.dirname(__file__), "..", "..",
                 "高噪声激光干涉条纹图像", "高噪声激光干涉条纹图像", "待处理图像")

img = read_bmp(os.path.join(B, "01.bmp"))
ref = read_bmp(os.path.join(B, "01-1.bmp"))

t0 = time.time()
med = median_filter(img.astype(np.float64), size=11)
print(f"median11 {time.time()-t0:.1f} s  std={med.std():.2f} band_std={bandpass(med).std():.2f}")

n = normalize(img, radius=61)
m = n["m"]
t0 = time.time()
wf = wff_filter(m, sigma_factor=6.0, power=8.0)
wff_full = n["bg"] + m.mean() + wf
print(f"wff {time.time()-t0:.1f} s  std={wff_full.std():.2f} band_std={bandpass(wff_full).std():.2f}")

bp_ref = bandpass(ref.astype(np.float64))
print(f"ref band_std={bp_ref.std():.2f}")
for name, a in (("median11", med), ("wff", wff_full), ("input", img.astype(np.float64))):
    print(f"  bandpass_ncc({name:8s}, ref) = {bandpass_ncc(a, ref):+.4f}")
print(f"  bandpass_ncc(median11, wff)  = {bandpass_ncc(med, wff_full):+.4f}")

# 尺度最优点（把 wff 的条纹幅度拉伸到与参考同能量时的 NCC，说明"只是亮度差"）
for k in (1.0, 2.0, 3.0, 3.6):
    tmp = n["bg"] + m.mean() + k * wf
    print(f"  按 k={k:3.1f} 放大条纹后 bandNCC vs ref = {bandpass_ncc(tmp, ref):+.4f}")
