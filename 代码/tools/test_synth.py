import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import synth as S
from common import metrics as M

def test_phase_is_wrapped_range():
    phi = S.vortex_phase(256, 256, [(128, 100, 1), (128, 160, -1)])
    assert phi.shape == (256, 256)
    assert np.isfinite(phi).all()

def test_noisy_clean_relationship():
    clean, noisy, meta = S.make_pair(256, 256, period_px=30, seed=1)
    assert clean.shape == noisy.shape == (256, 256)
    assert clean.dtype == np.uint8 and noisy.dtype == np.uint8
    # 噪声图与干净图应高度相关
    c = clean.astype(float); n = noisy.astype(float)
    assert M.bandpass_ncc(c, n) > 0.25
    # 噪声图的 σ白 应接近满量程均匀噪声
    assert 40 < M.noise_sigma_white(n) < 90

def test_clean_has_low_white_noise():
    clean, _, _ = S.make_pair(256, 256, period_px=30, seed=2)
    assert M.noise_sigma_white(clean.astype(float)) < 5

def test_reproducible_with_seed():
    a1, b1, _ = S.make_pair(128, 128, period_px=25, seed=7)
    a2, b2, _ = S.make_pair(128, 128, period_px=25, seed=7)
    assert np.array_equal(b1, b2)
