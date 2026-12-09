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
    """I = 128 + 50 cos(2πx/T)  → b=50, V=b/a=50/128 （Michelson 定义）

    注意：估计器内部用 σ=6 高斯预平滑（抗噪必需），其传递函数
        H(f) = exp(-2π²σ²f²)，f = 1/T
    对 T=30 的条纹 H=0.454，b 只能测到约 22.7，与"b=50"无法对齐——这是估计器
    的低通特性，不是实现错误。因此：
      · 定义校验用 T=120（H=0.952，可测到定义值，±10%）；
      · T=30 单独登记实测值，只要落在 0.35~0.55 倍即视为行为未漂移。
    """
    H, W = 512, 512
    x = np.arange(W)[None, :]

    # (1) 定义校验：T=120，衰减可忽略
    a = np.broadcast_to(128 + 50 * np.cos(2 * np.pi * x / 120.0), (H, W)).copy()
    b, V = M.modulation_visibility(a)
    assert abs(b - 50) / 50 < 0.10, b
    assert abs(V - 50 / 128) / (50 / 128) < 0.10, V

    # (2) 低通特性登记：T=30 的实测衰减
    a30 = np.broadcast_to(128 + 50 * np.cos(2 * np.pi * x / 30.0), (H, W)).copy()
    b30, _ = M.modulation_visibility(a30)
    assert 0.35 < b30 / 50 < 0.55, b30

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
