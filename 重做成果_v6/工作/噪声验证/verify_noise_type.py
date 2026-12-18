# -*- coding: utf-8 -*-
"""实测：这批图是否包裹相位、噪声是否满量程加性均匀、9–12是否相关、加性vs乘性。"""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.stats import skew, kurtosis
from scipy.ndimage import gaussian_filter

ROOT = Path(r"D:\05-个人数据\知识库\100-课程\数字图像处理\实验四")
sys.path.insert(0, str(ROOT / "重做成果_v6" / "代码"))
from v6_data import PAIRS, UNLABELED, load_input, load_pair

OUT = ROOT / "重做成果_v6" / "工作" / "噪声验证"
res = {"target_wrap": {}, "paired_residual": {}, "raw_inputs": {}, "noise_vs_signal": {}}


def moments(a):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "skew": float(skew(a.ravel())),
            "kurtosis_excess": float(kurtosis(a.ravel()))}


def wrap_stats(tgt):
    a = tgt.astype(np.float32)
    dx = np.diff(a, axis=1); dy = np.diff(a, axis=0)
    adx = np.abs(dx); ady = np.abs(dy)
    return {"n_edges": int(dx.size + dy.size),
            "absdiff_median": float(np.median(np.concatenate([adx.ravel()[::41], ady.ravel()[::41]]))),
            "absdiff_p99.9": float(np.percentile(np.concatenate([adx.ravel()[::41], ady.ravel()[::41]]), 99.9)),
            "jumps_gt120": int((adx > 120).sum() + (ady > 120).sum()),
            "jumps_gt120_percent": float((adx > 120).sum() + (ady > 120).sum()) / (dx.size + dy.size) * 100,
            "lo_to_hi_gt120": int((dx > 120).sum() + (dy > 120).sum()),
            "hi_to_lo_lt-120": int((dx < -120).sum() + (dy < -120).sum()),
            "values_le2_percent": float((a <= 2).mean() * 100),
            "values_ge253_percent": float((a >= 253).mean() * 100)}


def acf_corners(a, lags=(1, 2, 3, 4)):
    """用四角256²背景（避开中央图案）计算原始灰度去均值后的空间自相关。"""
    cs = [a[:256, :256], a[:256, -256:], a[-256:, :256], a[-256:, -256:]]
    out = {}
    for lag in lags:
        num = 0.0; den = 0.0; n = 0
        for c in cs:
            c = c.astype(np.float64); c = c - c.mean()
            for b in (c[:, :-lag] * c[:, lag:], c[:-lag, :] * c[lag:, :]):
                num += float(b.sum()); den += float((c * c).sum()); n += 1
        out[f"lag{lag}"] = num / den
    return out


def main():
    for pid in PAIRS:
        inp, tgt = load_pair(pid)
        res["target_wrap"][pid] = wrap_stats(tgt)
        d = inp.astype(np.float32) - tgt.astype(np.float32)  # 仅诊断，不是精确噪真值
        valid = (inp > 0) & (inp < 255)
        res["paired_residual"][pid] = dict(moments(d), inner_moments=moments(d[valid]),
                                           valid_fraction=float(valid.mean()),
                                           corr_abs_residual_target=float(np.corrcoef(np.abs(d[valid]).ravel()[::3], tgt[valid].ravel()[::3].astype(np.float32))[0, 1]))
    for tag in list(PAIRS) + UNLABELED:
        a = load_input(tag).astype(np.float32)
        ac = acf_corners(a)
        raw_m = moments(a)
        inner = a[(a > 0) & (a < 255)]
        res["raw_inputs"][tag] = dict(raw_m, inner_moments=moments(inner), zero_percent=float((a == 0).mean() * 100),
                                     sat_percent=float((a == 255).mean() * 100),
                                     hf_std_sigma1=self_hf(a), **ac)
    # 加性/乘性：成对比较 raw-target 差值在目标亮度分位的 std；乘性应随目标亮度上升
    bins = [0, 64, 128, 192, 256]
    for pid in PAIRS:
        inp, tgt = load_pair(pid); d = inp.astype(np.float32) - tgt.astype(np.float32); valid = (inp > 0) & (inp < 255)
        row = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = valid & (tgt >= lo) & (tgt < hi)
            row[f"{lo}-{hi}"] = float(d[m].std()) if m.any() else None
        res["noise_vs_signal"][pid] = row
    (OUT / "noise_verification.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("TARGET WRAP EVIDENCE")
    for pid, v in res["target_wrap"].items():
        print(pid, "jumps>120:", v["jumps_gt120"], f"({v['jumps_gt120_percent']:.4f}%)", "lo->hi", v["lo_to_hi_gt120"], "hi->lo", v["hi_to_lo_lt-120"], "p99.9abs", round(v["absdiff_p99.9"], 1), "medianabs", round(v["absdiff_median"], 2), "le2%/ge253%", round(v["values_le2_percent"], 2), round(v["values_ge253_percent"], 2))
    print("\nRAW STATS")
    for tag, v in res["raw_inputs"].items():
        print(f"{tag:8s} mean/std {v['mean']:6.1f}/{v['std']:5.1f} skew {v['skew']:5.2f} kurt {v['kurtosis_excess']:5.2f} zero {v['zero_percent']:4.1f}% sat {v['sat_percent']:4.1f}% lag1 {v['lag1']:.3f} lag2 {v['lag2']:.3f} lag3 {v['lag3']:.3f}")
    print("\nPAIRED RESIDUAL (raw-target) moments & |res| vs target corr")
    for pid, v in res["paired_residual"].items():
        print(f"{pid:8s} std {v['std']:.1f} skew {v['skew']:.2f} kurt {v['kurtosis_excess']:.2f} inner-kurt {v['inner_moments']['kurtosis_excess']:.2f} corr(|res|,target) {v['corr_abs_residual_target']:.3f}")
    print("\nRESIDUAL STD BY TARGET INTENSITY BIN (multiplicative would strongly rise with bins)")
    for pid, v in res["noise_vs_signal"].items():
        print(pid, {k: round(x, 1) if x is not None else None for k, x in v.items()})


def self_hf(a):
    return float((a - gaussian_filter(a, 1.2)).std())


if __name__ == "__main__":
    main()
