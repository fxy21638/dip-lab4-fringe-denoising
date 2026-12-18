# -*- coding: utf-8 -*-
"""v6 真实配对监督训练：显著性采样 + D4 增强 + 合成再退化 + 留出整图验证。"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from v6_data import PAIRS, ROOT, load_pair, matched_degrade, to_model_input
from v6_eval import image_metrics
from v6_infer import tile_infer, probability_to_u8
from v6_model import FringeUNet, charbonnier_loss, structure_loss

OUT = ROOT / "重做成果_v6"
MODEL_DIR = OUT / "模型"
WORK_DIR = OUT / "工作"
PREVIEW_DIR = WORK_DIR / "训练预览"
for d in (MODEL_DIR, PREVIEW_DIR):
    d.mkdir(parents=True, exist_ok=True)


def activity_cdf(tgt: np.ndarray) -> np.ndarray:
    """由训练目标的局部梯度能量给出核心/条纹附近的采样概率 CDF。"""
    a = gaussian_filter(tgt.astype(np.float32), 2.0)
    gy, gx = np.gradient(a)
    score = gaussian_filter(np.hypot(gx, gy), 14.0)
    lo = np.percentile(score, 55.0)
    p = np.clip(score - lo, 0, None).astype(np.float64).ravel()
    c = np.cumsum(p)
    return c / c[-1]


def sample_location(cdf: np.ndarray, shape, patch: int, rng, warm=False):
    h, w = shape
    if rng.random() < (0.45 if warm else 0.80):
        i = int(np.searchsorted(cdf, rng.random() * (cdf[-1] + 1e-30)))
        cy, cx = divmod(min(i, h * w - 1), w)
    else:
        cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
    y = int(np.clip(cy - patch // 2, 0, h - patch))
    x = int(np.clip(cx - patch // 2, 0, w - patch))
    return y, x


def augment(a: np.ndarray, b: np.ndarray, rng):
    k = int(rng.integers(0, 4))
    if k:
        a, b = np.rot90(a, k), np.rot90(b, k)
    if rng.random() < 0.5:
        a, b = a[:, ::-1], b[:, ::-1]
    if rng.random() < 0.5:
        a, b = a[::-1], b[::-1]
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def make_batch(ids, data, cdfs, rng, patch: int, batch: int, synth_prob: float, synth_warm: bool = False):
    xs, ys = [], []
    for _ in range(batch):
        pid = ids[int(rng.integers(0, len(ids)))]
        inp, tgt = data[pid]
        if not synth_warm and rng.random() < synth_prob:
            y, x = sample_location(cdfs[pid], tgt.shape, patch, rng)
            target = tgt[y:y + patch, x:x + patch].astype(np.float32)
            noisy = matched_degrade(target, rng, "white" if rng.random() < 0.6 else "corr")
            xi = to_model_input(noisy)
            yt = target / 255.0
        else:
            y, x = sample_location(cdfs[pid], tgt.shape, patch, rng)
            xi = to_model_input(inp[y:y + patch, x:x + patch])
            yt = tgt[y:y + patch, x:x + patch].astype(np.float32) / 255.0
        xi, yt = augment(xi, yt, rng)
        xs.append(xi)
        ys.append(yt)
    return (torch.from_numpy(np.stack(xs).astype(np.float32)).unsqueeze(1),
            torch.from_numpy(np.stack(ys).astype(np.float32)).unsqueeze(1))


def save_validation_preview(val_ids, data, probs, path, longest=720):
    tiles = []
    for pid in val_ids:
        inp, tgt = data[pid]
        p = probability_to_u8(probs[pid])
        row = []
        for name, a in [("noisy", inp), ("v6", p), ("teacher target", tgt)]:
            im = Image.fromarray(a).convert("RGB")
            im.thumbnail((longest, int(longest * a.shape[0] / a.shape[1])), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 190, 22], fill=(0, 0, 0))
            d.text((4, 3), f"{pid} {name}", fill=(255, 255, 0))
            row.append(im)
        tiles.append(np.concatenate([np.asarray(r) for r in row], axis=1))
    Image.fromarray(np.concatenate(tiles, axis=0)).save(path)


@torch.no_grad()
def validate(model, val_ids, data, tile=256, overlap=48):
    model.eval()
    probs, met = {}, {}
    for pid in val_ids:
        inp, tgt = data[pid]
        pr = tile_infer(model, to_model_input(inp), tile=tile, overlap=overlap, tta=False)
        probs[pid] = pr
        met[pid] = image_metrics(probability_to_u8(pr), tgt)
    return probs, met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v6_pilot")
    ap.add_argument("--train-ids", default="")
    ap.add_argument("--val-ids", default="01,ideal04")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--synth-prob", type=float, default=0.25)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--loss", choices=["full", "charb"], default="full")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--init", default="", help="仅加载权重，不恢复步数/优化器")
    ap.add_argument("--warm-synth", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    val_ids = [s for s in args.val_ids.split(",") if s]
    train_ids = [s for s in args.train_ids.split(",") if s] or [p for p in PAIRS if p not in val_ids]
    if set(train_ids) & set(val_ids):
        raise SystemExit("train/val 重叠，禁止数据泄漏")
    print(f"[{args.tag}] train={train_ids} val={val_ids} steps={args.steps} base={args.base} patch={args.patch} batch={args.batch} loss={args.loss} synth={args.synth_prob}", flush=True)
    full_data = {pid: load_pair(pid) for pid in set(train_ids + val_ids)}
    cdfs = {pid: activity_cdf(full_data[pid][1]) for pid in train_ids}
    tagdir = PREVIEW_DIR / args.tag
    tagdir.mkdir(parents=True, exist_ok=True)
    log_path = MODEL_DIR / f"{args.tag}_train_log.jsonl"
    logf = log_path.open("w", encoding="utf-8")

    model = FringeUNet(in_ch=1, base=args.base)
    if args.init:
        st = torch.load(args.init, map_location="cpu", weights_only=True)
        if isinstance(st, dict) and "state_dict" in st:
            st = st["state_dict"]
        model.load_state_dict(st)
        print("initialized from", args.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_score, best_step, t0 = -1e9, 0, time.time()
    config = vars(args) | {"train_ids": train_ids, "val_ids": val_ids}

    for step in range(1, args.steps + 1):
        ts = time.time()
        # 短 warmup + 余弦到初始学习率的 8%
        if step <= min(60, args.steps // 10):
            lr = args.lr * step / max(1, min(60, args.steps // 10))
        else:
            u = (step - min(60, args.steps // 10)) / max(1, args.steps - min(60, args.steps // 10))
            lr = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * u)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb, yb = make_batch(train_ids, full_data, cdfs, rng, args.patch, args.batch, args.synth_prob, args.warm_synth)
        model.train()
        pred = model(xb)
        if args.loss == "charb":
            loss = charbonnier_loss(pred, yb)
            parts = {"loss": float(loss.detach())}
        else:
            loss = structure_loss(pred, yb)
            parts = {"loss": float(loss.detach())}
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            row = {"step": step, "lr": lr, "elapsed": round(time.time() - t0, 1), "step_s": round(time.time() - ts, 2), **parts}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            logf.write(json.dumps(row) + "\n")
            logf.flush()
        if step % args.val_every == 0 or step == args.steps:
            probs, met = validate(model, val_ids, full_data)
            mean_psnr = float(np.mean([v["psnr"] for v in met.values()]))
            mean_ssim = float(np.mean([v["ssim"] for v in met.values()]))
            mean_cos = float(np.mean([v["gradient_cosine"] for v in met.values()]))
            score = mean_psnr + 20.0 * mean_ssim
            row = {"step": step, "val_psnr": mean_psnr, "val_ssim": mean_ssim,
                   "val_gradcos": mean_cos, "val_by_id": met, "elapsed": round(time.time() - t0, 1)}
            print("VALIDATE", json.dumps({"step": step, "psnr": round(mean_psnr, 3), "ssim": round(mean_ssim, 4),
                                          "gradcos": round(mean_cos, 4), "elapsed": round(time.time() - t0, 1)}), flush=True)
            logf.write(json.dumps(row) + "\n"); logf.flush()
            if score > best_score:
                best_score, best_step = score, step
                torch.save({"state_dict": model.state_dict(), "config": config, "step": step, "score": score}, MODEL_DIR / f"{args.tag}_best.pt")
                save_validation_preview(val_ids, full_data, probs, tagdir / "val_best.png")
                print("saved best step", step, "score", round(score, 3), flush=True)
            torch.save({"state_dict": model.state_dict(), "config": config, "step": step}, MODEL_DIR / f"{args.tag}_last.pt")
    (MODEL_DIR / f"{args.tag}_config.json").write_text(json.dumps(config | {"best_step": best_step, "best_score": best_score}, ensure_ascii=False, indent=2), encoding="utf-8")
    logf.close()
    print("DONE best step", best_step, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
