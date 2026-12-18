# -*- coding: utf-8 -*-
"""v7 相位域建模：预测 cos/sin 单位向量；真实配对+相关均匀噪声增广；整图留出。"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "重做成果_v6" / "代码", ROOT / "重做成果_v7" / "代码"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v6_data import PAIRS, load_input, load_pair, matched_degrade
from v6_eval import image_metrics
from phase_ops import target_vec, vec_to_u8, circular_chord_loss, wrapped_phase_error
from phase_model import ResidualPhaseDnCNN
from phase_infer import tile_predict_phase

OUT = ROOT / "重做成果_v7"
MODEL_DIR = OUT / "模型"; WORK = OUT / "工作"; PREVIEW = WORK / "预览"
MODEL_DIR.mkdir(exist_ok=True); PREVIEW.mkdir(exist_ok=True)


def load_data(ids):
    d = {}
    for pid in ids:
        inp, tgt = load_pair(pid)
        d[pid] = (inp.astype(np.float32) / 255.0, tgt.astype(np.float32) / 255.0)
    return d


def sample_batch(rng, train_ids, data, patch=48, batch=64, p_real=0.50, p_white=0.20, p_corr=0.30):
    xs, ys = [], []
    for _ in range(batch):
        pid = train_ids[int(rng.integers(len(train_ids)))]
        inp, tgt = data[pid]
        h, w = tgt.shape
        y = int(rng.integers(0, h - patch + 1)); x = int(rng.integers(0, w - patch + 1))
        tc = tgt[y:y + patch, x:x + patch].astype(np.float32)
        mode = float(rng.random())
        if mode < p_real:
            xi = inp[y:y + patch, x:x + patch].copy()
        elif mode < p_real + p_white:
            xi = matched_degrade(tc * 255.0, rng, "white").astype(np.float32) / 255.0
        else:
            xi = matched_degrade(tc * 255.0, rng, "corr").astype(np.float32) / 255.0
        k = int(rng.integers(0, 4))
        if k:
            xi, tc = np.rot90(xi, k), np.rot90(tc, k)
        if rng.random() < 0.5:
            xi, tc = xi[:, ::-1], tc[:, ::-1]
        if rng.random() < 0.5:
            xi, tc = xi[::-1], tc[::-1]
        xs.append(np.ascontiguousarray(xi, dtype=np.float32)); ys.append(np.ascontiguousarray(tc, dtype=np.float32))
    xb = torch.from_numpy(np.stack(xs))[:, None]
    yb = target_vec(torch.from_numpy(np.stack(ys)))
    return xb, yb


@torch.no_grad()
def validate(model, val_ids, data, tta=False, save_preview=None):
    model.eval(); rows = {}; imgs = {}
    for pid in val_ids:
        inp, tgt = data[pid]
        pv = tile_predict_phase(model, inp, tile=128, overlap=32, tta=tta, batch=32)
        u = vec_to_u8(torch.from_numpy(pv))
        m = image_metrics(u, tgt * 255.0)
        tv = target_vec(tgt[None, :, :])
        pv_t = torch.from_numpy(pv).unsqueeze(0)
        err = wrapped_phase_error(pv_t, tv).abs().mean().item()
        rows[pid] = m; rows[pid]["phase_mae_rad"] = float(err); imgs[pid] = u
    if save_preview is not None:
        tiles = []
        for pid in val_ids:
            a = (data[pid][0] * 255).round().astype(np.uint8); b = imgs[pid]; c = (data[pid][1] * 255).round().astype(np.uint8)
            for nm, arr in [("noisy", a), ("phase v7", b), ("teacher", c)]:
                im = Image.fromarray(arr).convert("RGB"); im.thumbnail((600, 375), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (600, 403), (15, 15, 15)); tile.paste(im, (0, 28))
                ImageDraw.Draw(tile).text((4, 3), f"{pid} {nm}", fill=(255, 235, 70)); tiles.append(tile)
        n = len(val_ids); grid = Image.new("RGB", (1800, 403 * n), (15, 15, 15))
        for i, t in enumerate(tiles): grid.paste(t, ((i % 3) * 600, (i // 3) * 403))
        grid.save(save_preview)
    return rows, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="phase_v7a")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--train-ids", default="01,3,ideal00,ideal01,ideal02,ideal03")
    ap.add_argument("--val-ids", default="ideal04,ideal05")
    ap.add_argument("--init", default=str(ROOT / "重做成果_v6" / "模型" / "classmate_v7_init.pth"))
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--p-real", type=float, default=0.50)
    ap.add_argument("--p-white", type=float, default=0.20)
    ap.add_argument("--p-corr", type=float, default=0.30)
    ap.add_argument("--init-features", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    random.seed(args.seed); rng = np.random.default_rng(args.seed)
    train_ids = [s for s in args.train_ids.split(",") if s]; val_ids = [s for s in args.val_ids.split(",") if s]
    if set(train_ids) & set(val_ids): raise SystemExit("train/val overlap")
    data = load_data(train_ids + val_ids)
    print(f"[{args.tag}] train={train_ids} val={val_ids} steps={args.steps} batch={args.batch} patch={args.patch} lr={args.lr} p_real/white/corr={args.p_real}/{args.p_white}/{args.p_corr}", flush=True)
    model = ResidualPhaseDnCNN()
    if args.init_features:
        missing = model.load_backbone_from_v7(args.init)
        print("loaded v7 backbone, missing backbone keys:", missing, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_score = -1e9; best_step = 0; t0 = time.time()
    logpath = MODEL_DIR / f"{args.tag}_train_log.jsonl"; logf = logpath.open("w", encoding="utf-8")
    warm = min(50, max(1, args.steps // 12))
    for step in range(1, args.steps + 1):
        ts = time.time()
        if step <= warm: lr = args.lr * step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups: g["lr"] = lr
        xb, yb = sample_batch(rng, train_ids, data, args.patch, args.batch, args.p_real, args.p_white, args.p_corr)
        model.train(); pred = model(xb); loss = circular_chord_loss(pred, yb)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % args.log_every == 0 or step == 1:
            row = {"step": step, "loss": float(loss.detach()), "lr": lr, "elapsed": round(time.time() - t0, 1), "step_s": round(time.time() - ts, 2)}
            print(json.dumps(row, ensure_ascii=False), flush=True); logf.write(json.dumps(row) + "\n"); logf.flush()
        if step % args.val_every == 0 or step == args.steps:
            rows, imgs = validate(model, val_ids, data, tta=False, save_preview=None)
            ps = float(np.mean([r["psnr"] for r in rows.values()])); ss = float(np.mean([r["ssim"] for r in rows.values()])); gc = float(np.mean([r["gradient_cosine"] for r in rows.values()]))
            score = ps + 20.0 * ss
            vr = {"step": step, "val_psnr": ps, "val_ssim": ss, "val_gradcos": gc, "score": score, "by_id": rows, "elapsed": round(time.time() - t0, 1)}
            print("VAL", json.dumps({k: vr[k] for k in ["step", "val_psnr", "val_ssim", "val_gradcos", "elapsed"]}), flush=True)
            logf.write(json.dumps(vr) + "\n"); logf.flush()
            if score > best_score:
                best_score, best_step = score, step
                torch.save({"state_dict": model.state_dict(), "ch": 32, "blocks": 5, "step": step, "score": score, "args": vars(args)}, MODEL_DIR / f"{args.tag}_best.pt")
                if not args.no_preview:
                    validate(model, val_ids, data, tta=False, save_preview=PREVIEW / f"{args.tag}_val_best.png")
                print("saved best", step, round(score, 3), flush=True)
            torch.save({"state_dict": model.state_dict(), "ch": 32, "blocks": 5, "step": step, "args": vars(args)}, MODEL_DIR / f"{args.tag}_last.pt")
    (MODEL_DIR / f"{args.tag}_config.json").write_text(json.dumps(vars(args) | {"best_step": best_step, "best_score": best_score}, ensure_ascii=False, indent=2), encoding="utf-8")
    logf.close(); print("DONE best", best_step, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
