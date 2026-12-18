from pathlib import Path

import numpy as np
from PIL import Image


def wft(x, n=64):
    h, w = x.shape
    s = n // 4
    z = np.pad(np.exp(2j * np.pi * x), n, mode="reflect")
    win = np.outer(np.hanning(n), np.hanning(n)).astype("f")
    out = np.zeros_like(z)
    for i in range(0, h + n + 1, s):
        blocks = np.lib.stride_tricks.sliding_window_view(z[i : i + n], (n, n))[0, ::s]
        f = np.fft.fft2(blocks * win)
        a = abs(f) / win.sum()
        b = np.fft.ifft2(f * np.clip(1 - (0.11 / (a + 1e-7)) ** 2, 0, 1))
        for j, t in enumerate(b):
            out[i : i + n, j * s : j * s + n] += t * win
    return out[n:-n, n:-n] / (1.5 * (n - 1) / n) ** 2


def read(p):
    return np.asarray(Image.open(p).convert("L"), dtype="f") / 255


def gray(x):
    return Image.fromarray(np.rint(255 * x.clip(0, 1)).astype("uint8"))


def smooth(x, r):
    for k in (0, 1):
        a = np.pad(
            x, [(r + 1, r) if j == k else (0, 0) for j in range(2)], mode="reflect"
        ).cumsum(k, dtype=float)
        x = (
            a.take(range(2 * r + 1, a.shape[k]), axis=k)
            - a.take(range(x.shape[k]), axis=k)
        ) / (2 * r + 1)
    return x.astype("f")


def restore(x):
    z = wft(x)
    a = smooth(smooth(np.pad(abs(z)[32:-32, 32:-32], 32, mode="reflect"), 30), 30)
    # Preserve narrow gaps inside the coherent fringe field
    support = smooth((a > 0.34).astype("f"), 74)
    a = np.maximum(a, 0.19 + 0.23 * np.clip((support - 0.28) / 0.32, 0, 1))
    c = np.clip((a - 0.215) / 0.19, 0, 1)
    c = c * c * (3 - 2 * c)
    return 0.5 + np.angle(-z) / (2 * np.pi), c


def error(x, y):
    d = x - y
    return (-10 * np.log10(np.mean(d * d)), np.mean(abs((d + 0.5) % 1 - 0.5)) * 360)


def metrics(y, x, m):
    # Agreement with the observation and circular second differences.
    a = np.exp(2j * np.pi * y)
    rough = abs(np.angle(a[1:-1, 1:-1] ** 2 * np.conj(a[:-2, 1:-1] * a[2:, 1:-1])))
    g = np.concatenate(
        [
            abs(np.diff(y, axis=k))[np.take(m, range(y.shape[k] - 1), axis=k)]
            for k in [0, 1]
        ]
    )
    return (
        np.cos(2 * np.pi * (y - x))[m].mean(),
        rough[m[1:-1, 1:-1]].mean(),
        g[g > 0.5].mean(),
    )


def main(root, base, dest):
    import shutil

    d = next(root.rglob("待处理图像")) if root.name != "待处理图像" else root
    for folder in ["结果", "相位", "权重", "对比"]:
        (dest / folder).mkdir(exist_ok=True, parents=True)
    rows = ["id,version,agreement,vertical_curvature_rad,wrap_jump,coverage"]
    tests = ["id,version,PSNR_dB,circular_MAE_deg"]
    for p in sorted(d.glob("*.bmp")):
        if "-" in p.stem:
            continue
        name = p.stem + ".png"
        old = base / name
        target = dest / "结果" / name
        if p.stem not in ("9", "10", "11", "12"):
            shutil.copyfile(old, target)
            assert target.read_bytes() == old.read_bytes()
            ref = p.with_name(p.stem + "-1.bmp")
            if ref.exists():
                truth = read(ref)
                tests.append(f"{p.stem},v6.1,%f,%f" % error(read(old), truth))
                # Controlled phase noise stress test on a fixed central crop.
                t = truth[280:920, 640:1280]
                noise = (
                    smooth(np.random.default_rng(42).standard_normal(t.shape), 1) * 3
                )
                noisy = (t + 0.17 * noise) % 1
                for tag, b in [
                    ("synthetic", noisy),
                    ("synthetic_WFT", restore(noisy)[0]),
                ]:
                    tests.append(f"{p.stem},{tag},%f,%f" % error(b, t))
            continue
        x = read(p)
        y, c = restore(x)
        gray(y).save(dest / "相位" / name)
        gray(c).save(dest / "权重" / name)
        gray(0.5 + c * (y - 0.5)).save(target)
        m = c > 0.95
        before = read(old)
        for tag, b in [("v6.1", before), ("WFT", read(dest / "相位" / name))]:
            rows.append(f"{p.stem},{tag},%f,%f,%f,%f" % (*metrics(b, x, m), m.mean()))
        gray(np.hstack([x, before, read(target)])).resize(
            (1800, round(600 * x.shape[0] / x.shape[1])), Image.Resampling.LANCZOS
        ).save(dest / "对比" / name)
    (dest / "metrics.csv").write_text("\n".join(rows))
    (dest / "reference.csv").write_text("\n".join(tests))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument(
        "--base", type=Path, default=Path("重做成果_v6/结果/最终交付/恢复版_数据版")
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    main(args.raw, args.base, args.out)
