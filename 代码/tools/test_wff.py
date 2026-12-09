import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "传统方法"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wff import wff_filter
from common import metrics as M

def _sine(H=512, W=512, T=30.0, theta=0.0, amp=50.0, base=128.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    k = 2 * np.pi / T
    return base + amp * np.cos(k * (xx * np.cos(theta) + yy * np.sin(theta)))

def test_preserves_clean_sine_psnr():
    """无噪声输入必须几乎原样通过（滤波器组要能重建自身）。

    wff_filter 返回零均值条纹重建，故与 s - s.mean() 比较。
    """
    s = _sine(T=30)
    tgt = s - s.mean()
    out = wff_filter(s, periods=(12, 18, 26, 36, 50, 70), n_orient=8)
    mse = np.mean((tgt - out) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse)
    assert psnr > 30, f"PSNR={psnr:.1f} dB (要求 >30)"

def test_denoises_white_noise():
    """加满量程白噪声后，SNR 必须大幅提升"""
    rng = np.random.default_rng(0)
    s = _sine(T=30)
    tgt = s - s.mean()
    n = s + rng.normal(0, 74, s.shape)
    out = wff_filter(n)
    mse_in = np.mean((n - n.mean() - tgt) ** 2)
    mse_out = np.mean((out - tgt) ** 2)
    gain_db = 10 * np.log10(mse_in / mse_out)
    assert gain_db > 10, f"增益仅 {gain_db:.1f} dB (要求 >10)"

def test_handles_multiple_orientations():
    for theta in (0.0, np.pi / 4, np.pi / 2):
        s = _sine(T=26, theta=theta)
        tgt = s - s.mean()
        out = wff_filter(s)
        mse = np.mean((tgt - out) ** 2)
        assert 10 * np.log10(255 ** 2 / mse) > 30, f"theta={theta}"

def test_preserves_varying_period():
    """周期从 12 变到 60 px 的图，两端的重建都要能过"""
    for T in (12, 20, 60):
        s = _sine(T=T)
        tgt = s - s.mean()
        out = wff_filter(s)
        mse = np.mean((tgt - out) ** 2)
        assert 10 * np.log10(255 ** 2 / mse) > 28, f"T={T}"

def test_kernel_alignment_regression():
    """守卫：单核 + power=1 时必须几乎原样重建（防 FFT 卷积核对齐 bug 复发）。

    历史上 `fft2(ker, s=shape)` 把核钉在画布左上角，各核 size 不同 → 输出平移量不同，
    融合时互相错位，T=30 正弦的 PSNR 曾掉到 1.5 dB。单核（power=1 时权重会被除掉，
    输出恰为 2Re(c_k)）去掉边界 64 px 后 NCC 必须 > 0.99。
    """
    T = 30.0
    s = _sine(T=T, theta=0.0)
    tgt = s - s.mean()
    out = wff_filter(s, periods=(T,), n_orient=1, power=1.0)
    b = 64
    ncc = np.corrcoef(out[b:-b, b:-b].ravel(), tgt[b:-b, b:-b].ravel())[0, 1]
    assert ncc > 0.99, f"NCC={ncc:.4f}"
