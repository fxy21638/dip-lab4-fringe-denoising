# -*- coding: utf-8 -*-
"""Task 6 验收：读 结果/指标表.csv，判定两条判据（以用户 v3 消息为准）。"""
import csv, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
rows = list(csv.DictReader(open(os.path.join(ROOT, "结果", "指标表.csv"), encoding="utf-8-sig")))

task = {}
for r in rows:
    if r["tag"] == "task":
        task.setdefault(r["file"], {})[r["method"]] = r

n_sw, n_art, ratios = 0, 0, []
for f, d in sorted(task.items(), key=lambda t: int(t[0])):
    a, b = d.get("wff"), d.get("median")
    if not a or not b:
        continue
    s1 = float(a["sigma_white"]) <= float(b["sigma_white"])
    ratio = float(a["artifact_density"]) / max(float(b["artifact_density"]), 1e-12)
    s2 = float(a["artifact_density"]) < 0.6 * float(b["artifact_density"])
    n_sw += s1
    n_art += s2
    ratios.append(round(ratio, 2))
    print(f"{f:>3}  σ白 wff={a['sigma_white']:>6} med={b['sigma_white']:>6} {'PASS' if s1 else 'FAIL'}"
          f" | art wff={a['artifact_density']:>8} med={b['artifact_density']:>8} ratio={ratio:6.2f}"
          f" {'PASS' if s2 else 'FAIL'}")

n = len(ratios)
print(f"\n判据1 σ白_wff ≤ σ白_median      : {n_sw}/{n}  （要求 {n}/{n}）")
print(f"判据2 art_wff < 0.6×art_median  : {n_art}/{n}  （要求 ≥6/8）")
print(f"ratio 列表: {ratios}")
