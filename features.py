"""Window features for Arm A. 8 s windows, 1 s hop, on a common 1 s grid."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

FS_BVP, FS_ACC, FS_SLOW = 64, 32, 4
WIN_S, HOP_S = 8, 1
SOS = butter(3, [0.5, 4.0], btype="band", fs=FS_BVP, output="sos")
LAG_MIN, LAG_MAX = int(0.3 * FS_BVP), int(1.5 * FS_BVP)

def _windows(x, fs):
    w, h = WIN_S * fs, HOP_S * fs
    n = (len(x) - w) // h + 1
    if n <= 0:
        return np.empty((0, w), x.dtype)
    return np.lib.stride_tricks.as_strided(x, (n, w), (x.strides[0] * h, x.strides[0]))

def bvp_features(bvp_seg, chunk=20000):
    """Returns periodicity and amplitude per window of one continuous segment."""
    y = sosfiltfilt(SOS, bvp_seg.astype(np.float64)).astype(np.float32)
    W = _windows(y, FS_BVP)
    per = np.empty(len(W), np.float32); amp = np.empty(len(W), np.float32)
    nfft = 2 * W.shape[1] if len(W) else 1024
    for i in range(0, len(W), chunk):
        w = W[i:i + chunk].astype(np.float32)
        w = w - w.mean(1, keepdims=True)
        p5, p95 = np.percentile(w, [5, 95], axis=1)
        amp[i:i + chunk] = p95 - p5
        F = np.fft.rfft(w, nfft, axis=1)
        ac = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :W.shape[1]]
        ac = ac / np.maximum(ac[:, :1], 1e-9)
        per[i:i + chunk] = ac[:, LAG_MIN:LAG_MAX + 1].max(1)
    return per, amp

def acc_motion(acc_seg):
    mag = np.sqrt((acc_seg.astype(np.float32) ** 2).sum(1))
    W = _windows(mag, FS_ACC)
    return W.std(1).astype(np.float32)

def slow_mean(x_seg):
    W = _windows(x_seg.astype(np.float32), FS_SLOW)
    return W.mean(1).astype(np.float32)
