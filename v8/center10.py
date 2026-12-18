import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


from refine import gray, read, restore


def recover(z):
    u = z[390:830, 1030:1280].astype("complex64")
    y, x = np.indices(u.shape)
    grid = np.zeros((45, 26, 11, 15))
    for j, i in np.ndindex(grid.shape[:2]):
        a = z[360 + j * 10 : 420 + j * 10, 1006 + i * 10 : 1054 + i * 10]
        f = abs(np.fft.fft2(a * np.outer(np.hanning(60), np.hanning(48)), (128, 128)))
        f[:, 15:] = 0
        f[:, 0] = 0
        f[6:-5] = 0
        grid[j, i] = f[np.arange(-5, 6), :15]
    power = gaussian_filter(grid**2, (1.65, 1.65, 0.6, 0.6))
    gy, gx = np.unravel_index(power.reshape(45, 26, -1).argmax(-1), (11, 15))
    grid = [gy.astype(float) - 5, gx.astype(float)]
    dy, dx = [
        map_coordinates(gaussian_filter((g + 64) % 128 - 64, 0.9), [y / 10, x / 10])
        * 2
        * np.pi
        / 128
        for g in grid
    ]
    dx, dy = dx.astype("f"), dy.astype("f")
    out = 0j
    for j in range(-32, 33, 1):
        for i in range(-24, 25, 1):
            out += np.roll(u, (-j, -i), (0, 1)) * np.exp(
                -0.5 * ((j / 14) ** 2 + (i / 10) ** 2) - 1j * (i * dx + j * dy)
            )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    raw = read(args.image)
    if raw.shape != (1200, 1920) or args.image.name != "10.bmp":
        parser.error("Expected original 1920x1200 10.bmp")
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    phase, w = restore(raw)
    old = 0.5 + w * (phase - 0.5)
    z = recover(np.exp(2j * np.pi * raw))
    roi = np.s_[390:830, 1030:1280]
    r, s = np.indices(z.shape)
    blend = np.clip(
        np.minimum(np.minimum(r, 439 - r) - 32, np.minimum(s, 249 - s) - 24) / 30, 0, 1
    )
    blend = blend**2 * (3 - 2 * blend)
    a = np.exp(2j * np.pi * phase[roi])
    phase[roi] = (
        np.angle((1 - blend) * a + blend * z / (abs(z) + 1e-8)) / (2 * np.pi) % 1
    )
    w[roi] = np.maximum(w[roi], blend)
    new = 0.5 + w * (phase - 0.5)
    gray(new).save(dest / "10.png")
    gray(phase).save(dest / "10_phase.png")
    crop = np.s_[445:765, 960:1350]
    gray(np.hstack([old[crop], new[crop]])).save(dest / "compare.png")
    lines = ["row_y,left_x,right_x,spacing_px"]
    for y in range(560, 641):
        p = phase[y, 1090:1211]
        k = np.where(np.diff(p) < -0.5)[0]
        pos = 1090 + k + (1 - p[k]) / (1 + p[k + 1] - p[k])
        for l, h in zip(pos, pos[1:]):
            lines.append(f"{y},{l:.3f},{h:.3f},{h - l:.3f}")
        if y % 20 == 0:
            print(y, np.round(np.diff(pos), 2))
    (dest / "spacing.csv").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
