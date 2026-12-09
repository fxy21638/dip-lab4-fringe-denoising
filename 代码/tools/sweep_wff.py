# -*- coding: utf-8 -*-
"""在合成数据上扫描 WFF 参数，输出 PSNR 表。

⚠️ PSNR 口径（很重要）：
`wff_filter` 返回的是**零均值、只含条纹项**的重建；而 `clean = b + a·cosφ` 含直流
（b≈120）与低频斑块。若直接 psnr(out, clean)，MSE 会被这 120 的直流差主导，
恒等于约 6.5 dB，与滤波好坏无关。
因此**必须以「真值条纹项」为参考**：tgt = a·cosφ（并去均值）。
这是"滤波输出 vs 真值条纹"，才是干净的信噪比增益。

实现说明：同一张图、同一个 sigma_factor 下的 48 个复响应与 power/thresh 无关，
所以先用 `gabor_responses` 取一次响应（存下来），再用 `fuse_fringe_multi`
一次遍历算出全部组合，避免 27 组重复卷积（27 × 8 次 ≈ 20 分钟 → 约 3 分钟）。
"""
import sys, os, itertools, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "传统方法"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wff import gabor_responses, fuse_fringe_multi
from common.synth import make_pair

def psnr(x, y):
    mse = np.mean((x.astype(float) - y.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))

def fringe_truth(meta):
    """真值条纹项 a·cosφ，去均值后与 wff_filter 的输出同口径。"""
    t = meta["a"] * np.cos(meta["phi"])
    return t - t.mean()

cases = []
for period in (12, 20, 30, 45):
    for noise in ("uniform", "gauss"):
        clean, noisy, meta = make_pair(384, 384, period_px=period, noise=noise, seed=11)
        cases.append((period, noise, clean, noisy, fringe_truth(meta)))

configs = list(itertools.product((2.0, 4.0, 8.0), (0.0, 0.5, 1.0)))
sigmas = (3.0, 4.0, 6.0, 8.0, 10.0)
# 注：计划给的范围是 (3, 4, 6)；首轮扫描最优落在边界 sf=6，属于"最优可能在格点外"
# 的典型信号，故把 8/10 一并补上，避免把参数选在网格边缘（结论见验收日志）。

rows = []
ps_in = []
for period, noise, clean, noisy, tgt in cases:
    ps_in.append(psnr(noisy - noisy.mean(), tgt))
ps_in_mean = float(np.mean(ps_in))

t0 = time.time()
for sf in sigmas:
    # 每组 (sf) 把 8 张图的响应各算一次并缓存
    resps_all = [list(gabor_responses(noisy, sigma_factor=sf)) for (_, _, _, noisy, _) in cases]
    outs = {cfg: [] for cfg in configs}
    for i, (period, noise, clean, noisy, tgt) in enumerate(cases):
        fused = fuse_fringe_multi(iter(resps_all[i]), configs)
        for cfg in configs:
            outs[cfg].append(psnr(fused[cfg], tgt))
    for cfg in configs:
        rows.append({"sigma_factor": sf, "power": cfg[0], "thresh": cfg[1],
                     "psnr_in": round(ps_in_mean, 2),
                     "psnr_out": round(float(np.mean(outs[cfg])), 2),
                     "gain_db": round(float(np.mean(outs[cfg])) - ps_in_mean, 2)})
    print(f"sf={sf} 完成，累计 {time.time()-t0:.0f} s", flush=True)

rows.sort(key=lambda r: -r["gain_db"])
print(f"{'sigma_factor':>12s} {'power':>6s} {'thresh':>7s} {'psnr_in':>8s} {'psnr_out':>9s} {'gain_db':>8s}")
for r in rows[:10]:
    print(f"{r['sigma_factor']:12.1f} {r['power']:6.1f} {r['thresh']:7.1f} "
          f"{r['psnr_in']:8.2f} {r['psnr_out']:9.2f} {r['gain_db']:8.2f}")

out_path = os.path.join(os.path.dirname(__file__), "..", "..", "结果", "wff_sweep.json")
json.dump(rows, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved", out_path)
