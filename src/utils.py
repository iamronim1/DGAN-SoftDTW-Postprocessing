
import numpy as np
from scipy.signal import savgol_filter

def zscore(x):
    x = np.asarray(x, float)
    s = x.std(ddof=0)
    return (x - x.mean()) / (s if s > 0 else 1.0)

def smooth_phi(phi, window=9, poly=2):
    window = max(3, int(window) | 1)
    poly = min(poly, window - 1)
    try:
        return savgol_filter(phi.astype(float), window_length=window, polyorder=poly, mode="nearest")
    except Exception:
        return phi.astype(float)
