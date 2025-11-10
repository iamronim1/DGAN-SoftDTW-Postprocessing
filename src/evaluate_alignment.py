
import numpy as np
import pandas as pd
from scipy.signal import welch, periodogram
from scipy.stats import pearsonr
from scipy.spatial.distance import cosine as cosine_distance
from statsmodels.tsa.stattools import acf

try:
    from .original_compat import spectral_similarity as orig_spec, acf_similarity as orig_acf
    USE_ORIGINAL_FUNCS = True
except Exception:
    USE_ORIGINAL_FUNCS = False

def zscore(x):
    x = np.asarray(x, dtype=float)
    s = x.std(ddof=0)
    return (x - x.mean()) / (s if s > 0 else 1.0)

def correlation(real, aligned):
    r = pearsonr(np.asarray(real, float), np.asarray(aligned, float))[0]
    return float(r)

def spectral_similarity(real, aligned):
    _, Pxx = welch(np.asarray(real, float))
    _, Pyy = welch(np.asarray(aligned, float))
    k = min(len(Pxx), len(Pyy))
    return float(np.corrcoef(Pxx[:k], Pyy[:k])[0, 1])

def spectral_similarity_periodogram(real, aligned):
    _, Pxx = periodogram(np.asarray(real, float))
    _, Pyy = periodogram(np.asarray(aligned, float))
    k = min(len(Pxx), len(Pyy))
    return float(np.corrcoef(Pxx[:k], Pyy[:k])[0, 1])

def spectral_cosine_similarity(real, aligned, method="welch"):
    if method == "welch":
        _, Pxx = welch(np.asarray(real, float)); _, Pyy = welch(np.asarray(aligned, float))
    else:
        _, Pxx = periodogram(np.asarray(real, float)); _, Pyy = periodogram(np.asarray(aligned, float))
    k = min(len(Pxx), len(Pyy))
    if np.linalg.norm(Pxx[:k]) * np.linalg.norm(Pyy[:k]) == 0:
        return 0.0
    return float(1.0 - cosine_distance(Pxx[:k], Pyy[:k]))

def acf_similarity(real, aligned, nlags=40):
    a = acf(np.asarray(real, float), nlags=nlags, fft=True)
    b = acf(np.asarray(aligned, float), nlags=nlags, fft=True)
    k = min(len(a), len(b))
    return float(np.corrcoef(a[:k], b[:k])[0, 1])

def spectral_similarity_original(real, aligned):
    if not USE_ORIGINAL_FUNCS:
        return spectral_similarity(real, aligned)
    return float(orig_spec(real, aligned))

def acf_similarity_original(real, aligned, nlags=40):
    if not USE_ORIGINAL_FUNCS:
        return acf_similarity(real, aligned, nlags=nlags)
    return float(orig_acf(real, aligned, nlags))

def crosscorr_peak_lag(a, b, maxlag=100):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a0, b0 = a - a.mean(), b - b.mean()
    corr = np.correlate(a0, b0, mode='full')
    lags = np.arange(-len(a) + 1, len(a))
    m = (lags >= -maxlag) & (lags <= maxlag)
    corr_cut = corr[m]; lags_cut = lags[m]
    return int(lags_cut[np.argmax(corr_cut)])

def scorecard(real_z, syn_z, aligned_z, gamma, maxlag=50, acf_lags=40):
    from tslearn.metrics import soft_dtw
    soft_before = float(soft_dtw(real_z.reshape(-1,1), syn_z.reshape(-1,1), gamma=gamma))
    soft_after  = float(soft_dtw(real_z.reshape(-1,1), aligned_z.reshape(-1,1), gamma=gamma))
    corr_before = correlation(real_z, syn_z); corr_after  = correlation(real_z, aligned_z)
    lag_before  = crosscorr_peak_lag(real_z, syn_z, maxlag=maxlag); lag_after = crosscorr_peak_lag(real_z, aligned_z, maxlag=maxlag)
    spec_before = spectral_similarity(real_z, syn_z); spec_after  = spectral_similarity(real_z, aligned_z)
    acf_before  = acf_similarity(real_z, syn_z, nlags=acf_lags); acf_after = acf_similarity(real_z, aligned_z, nlags=acf_lags)
    df = pd.DataFrame({
        "Metric": ["Soft-DTW (γ)", "Correlation", "Abs Peak Lag", "Spectral Similarity", "ACF Similarity"],
        "Before": [soft_before, corr_before, abs(lag_before), spec_before, acf_before],
        "After":  [soft_after,  corr_after,  abs(lag_after),  spec_after,  acf_after],
    })
    df["Δ (After - Before)"] = df["After"] - df["Before"]
    return df
