import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import metrics as M

rng = np.random.default_rng(0)

def test_noise_sigma_uniform():
    """满量程均匀噪声 σ 应 ≈ 255/sqrt(12)=73.6"""
    a = rng.uniform(0, 255, (600, 600))
    assert abs(M.noise_sigma_white(a) - 73.6) / 73.6 < 0.05

def test_noise_sigma_gauss():
    a = rng.normal(128, 20, (600, 600))
    assert abs(M.noise_sigma_white(a) - 20) / 20 < 0.05

def test_visibility_on_known_sine():
    """I = 128 + 50·cos(2πx/120) → b≈50·0.951·0.952≈45.3，V=b/a≈0.354

    两个系统性偏低来源（必须知道，否则会误以为指标有 bug）：
      1) b 用 p95−p5 估计：对纯正弦，cos 的 95 分位是 ±0.951，故 b 本身就低 4.9%；
      2) 估计器先做 σ=6 高斯预平滑：对 T=120 再衰减 exp(−2π²σ²/T²)=0.952。
    合起来 ≈0.905，所以容差取 15%。
    """
    H, W = 512, 512
    x = np.arange(W)[None, :]
    a = np.broadcast_to(128 + 50 * np.cos(2 * np.pi * x / 120.0), (H, W)).copy()
    b, V = M.modulation_visibility(a)
    assert abs(b - 45.3) / 45.3 < 0.15, f"b={b:.2f}"
    assert abs(V - 45.3 / 128) / (45.3 / 128) < 0.15, f"V={V:.4f}"

def test_estimator_lowpass_characteristic():
    """把预平滑造成的偏差钉成已知常量，防止有人改 sigma 后 V 全部不可比。

    σ=6 对 T=30 的传递是 exp(−2π²·36/900)=0.454，故 b 只能测到 ≈50·0.951·0.454≈21.6。
    """
    H, W = 512, 512
    x = np.arange(W)[None, :]
    a = np.broadcast_to(128 + 50 * np.cos(2 * np.pi * x / 30.0), (H, W)).copy()
    b, _ = M.modulation_visibility(a)
    expected = 50 * 0.951 * 0.454
    assert abs(b - expected) / expected < 0.15, f"b={b:.2f}, expected≈{expected:.2f}"

def test_bandpass_ncc_identity():
    H, W = 512, 512
    x = np.arange(W)[None, :] + np.arange(H)[:, None]
    a = np.cos(2 * np.pi * x / 25.0)
    assert M.bandpass_ncc(a, a) > 0.999

def test_bandpass_ncc_orthogonal():
    H, W = 512, 512
    x = np.arange(W)[None, :] + np.arange(H)[:, None]
    a = np.cos(2 * np.pi * x / 25.0)
    b = np.cos(2 * np.pi * x / 25.0 + np.pi / 2)
    assert abs(M.bandpass_ncc(a, b)) < 0.05

def test_artifact_density_clean_vs_blocky():
    """干净正弦的伪结构密度应低于块状噪声图"""
    H, W = 512, 512
    x = np.arange(W)[None, :] + np.arange(H)[:, None]
    clean = 128 + 40 * np.cos(2 * np.pi * x / 30.0)
    blocky = rng.uniform(0, 255, (H, W))
    assert M.artifact_density(clean) < M.artifact_density(blocky)
