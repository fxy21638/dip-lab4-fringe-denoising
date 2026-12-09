# -*- coding: utf-8 -*-
"""Step 37: 把 35/36 两轮的普查结果汇总成一张 markdown 表（只跑 01.bmp）。"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTD = os.path.join(ROOT, "结果", "对比图")

a = json.load(open(os.path.join(OUTD, "all_methods_01.json"), encoding="utf-8"))
c = json.load(open(os.path.join(OUTD, "tune_params_01.json"), encoding="utf-8"))
rows = a["rows"] + [dict(r, fam="T") for r in c]
rows.sort(key=lambda r: (-r["detail_fg"], r["noise_bg"]))

fam_name = {"S": "单个", "C": "组合", "O": "本链路", "T": "调参"}
lines = [
    "# 01.bmp 方法普查（单图，768² 输入 / 560² 显示）",
    "",
    "> 由 `预分析/35_all_methods.py`、`36_tune_params.py` 生成；`37_make_summary.py` 汇总。",
    "> 数字仅作相对参考 —— 交接说明 四 已记录：σ白/带通类指标会被『与噪声相关的残差』抬高。",
    "",
    "| 方法 | 族 | σ白 | 背景伪纹理↓ | 条纹细节↑ | plateau↓ | 秒 |",
    "|---|---|---|---|---|---|---|",
]
for r in rows:
    lines.append(f"| {r['name']} | {fam_name[r['fam']]} | {r['sigma_white']:.2f} | "
                 f"{r['noise_bg']:.2f} | {r['detail_fg']:.2f} | {r['plateau']:.4f} | "
                 f"{r.get('sec', float('nan')):.2f} |" if 'sec' in r else
                 f"| {r['name']} | {fam_name[r['fam']]} | {r['sigma_white']:.2f} | "
                 f"{r['noise_bg']:.2f} | {r['detail_fg']:.2f} | {r['plateau']:.4f} | - |")
p = os.path.join(ROOT, "结果", "方法普查_01.md")
open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("saved", p, f"{len(rows)} 行")
