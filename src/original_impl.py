# Install necessary packages.
# The 'gretel-synthetics' library handles the DGAN model.
!pip install gretel-synthetics pandas matplotlib seaborn category-encoders --no-deps numpy tslearn

# --- Imports ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as md
import torch

from sklearn.preprocessing import StandardScaler  # or MinMaxScaler
from scipy.stats import zscore, pearsonr, shapiro
from scipy.signal import correlate, savgol_filter, periodogram, welch
from scipy.spatial.distance import cosine
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera

from tslearn.metrics import soft_dtw, dtw_path
from tslearn import metrics as ts_metrics

from gretel_synthetics.timeseries_dgan.dgan import DGAN
from gretel_synthetics.timeseries_dgan.config import DGANConfig, OutputType

# --- Load time series from CSV ---
path = "/content/UNRATE.csv"  # Update path as needed
raw_df = pd.read_csv(path)

# --- Identify the value column ---
value_candidates = ["value", "Value", "RATE", "rate"]
val_col = next((c for c in value_candidates if c in raw_df.columns), None)

if val_col is None:
    numeric_cols = [c for c in raw_df.columns if pd.api.types.is_numeric_dtype(raw_df[c])]
    if not numeric_cols:
        tmp = raw_df.apply(pd.to_numeric, errors="coerce")
        numeric_cols = [c for c in tmp.columns if pd.api.types.is_numeric_dtype(tmp[c])]
        if not numeric_cols:
            raise ValueError("No numeric column found to use as 'value'.")
        raw_df[numeric_cols] = tmp[numeric_cols]
    val_col = numeric_cols[0]

# --- Clean and normalize the value column ---
df = raw_df[[val_col]].copy()
df.columns = ["value"]
df["value"] = pd.to_numeric(df["value"], errors="coerce")
df = df.dropna().reset_index(drop=True)
df["timestamp"] = pd.RangeIndex(start=0, stop=len(df))

# --- Normalize using StandardScaler (z-score) ---
scaler = StandardScaler()
df["value"] = scaler.fit_transform(df[["value"]])

# Optional: confirm shape and stats
print(f"Loaded {len(df)} rows using column '{val_col}'")
print("Mean:", round(df['value'].mean(), 4), "| Std Dev:", round(df['value'].std(), 4))

# Build overlapping sequences (features) for DGAN
series = df["value"].to_numpy(dtype=float)
seq_len = 48
features = [series[i:i+seq_len] for i in range(len(series) - seq_len)]
features = np.asarray(features).reshape(-1, seq_len, 1)

# Configure and train the DGAN model
config = DGANConfig(
    max_sequence_len=features.shape[1],
    sample_len=seq_len,
    batch_size=min(1000, max(32, features.shape[0])),
    apply_feature_scaling=True,
    apply_example_scaling=False,
    use_attribute_discriminator=False,
    generator_learning_rate=1e-4,
    discriminator_learning_rate=1e-4,
    epochs=1000,
)
model = DGAN(config)
model.train_numpy(features, feature_types=[OutputType.CONTINUOUS] * features.shape[2])

# Generate synthetic sequences and fold them into a full series
N = len(series)
num_samples = N - seq_len + 1
_, synthetic_features = model.generate_numpy(num_samples)
synthetic_features = np.asarray(synthetic_features)

def fold_back(seqs):
    K, L = seqs.shape[0], seqs.shape[1]
    s = np.zeros(K+L); c = np.zeros(K+L)
    for i in range(K):
        s[i:i+L] += seqs[i, :, 0]
        c[i:i+L] += 1
    return (s / np.maximum(c,1))[:K+L-1]

syn_series = fold_back(synthetic_features)[:N]
real_series = series

# Z-score both
real_z = zscore(real_series)
syn_z = zscore(syn_series)

# --- Soft-DTW Alignment Pipeline with Fallback, Smoothing, and Diagnostics ---

# --- Parameters ---
gamma_factor = 0.01
max_lag = 50
band_frac = 0.008
phi_window = 9
alpha = 4

# --- Helper Functions ---
def crosscorr_peak_lag(a, b, maxlag=100):
    a0, b0 = a - np.mean(a), b - np.mean(b)
    corr = correlate(a0, b0, mode='full')
    lags = np.arange(-len(a)+1, len(a))
    mask = (lags >= -maxlag) & (lags <= maxlag)
    corr_cut = corr[mask]; lags_cut = lags[mask]
    return int(lags_cut[np.argmax(corr_cut)])

def soft_alignment_cost_matrix(x, y, gamma):
    outs = []
    try: outs.append(ts_metrics.soft_dtw_alignment(x, y, gamma=gamma))
    except TypeError: pass
    try: outs.append(ts_metrics.soft_dtw_alignment(x, y, gamma=gamma, return_alignment=True))
    except TypeError: pass
    try: outs.append(ts_metrics.soft_dtw_alignment(x, y, gamma, True))
    except Exception: pass
    for out in outs:
        if isinstance(out, tuple) and len(out) == 2:
            a0, a1 = out
            if hasattr(a0, "ndim") and np.ndim(a0) == 2:
                return float(np.asarray(a1)), np.asarray(a0)
            if hasattr(a1, "ndim") and np.ndim(a1) == 2:
                return float(np.asarray(a0)), np.asarray(a1)
    raise RuntimeError("soft_dtw_alignment did not return a usable alignment matrix.")

def spectral_similarity(a, b):
    f_a, P_a = periodogram(a)
    f_b, P_b = periodogram(b)
    P_b_on_a = np.interp(f_a, f_b, P_b, left=0.0, right=0.0)
    return 1 - cosine(P_a, P_b_on_a)

def acf_similarity(a, b, nlags=20):
    acf_a = [np.corrcoef(a[:-k], a[k:])[0,1] for k in range(1, nlags+1)]
    acf_b = [np.corrcoef(b[:-k], b[k:])[0,1] for k in range(1, nlags+1)]
    return 1 - cosine(acf_a, acf_b)

# --- Standardize Inputs ---
real_z = zscore(real_series)
syn_z  = zscore(syn_series)
gamma  = gamma_factor * np.var(real_z)

# --- Pre-shift synthetic by lag ---
lag0   = crosscorr_peak_lag(real_z, syn_z, maxlag=max_lag)
syn_z0 = np.roll(syn_z, -lag0)

# --- Alignment ---
used_soft = False
try:
    cost_soft, A = soft_alignment_cost_matrix(real_z.reshape(-1,1), syn_z0.reshape(-1,1), gamma)
    A = (A + 1e-12); A = A / A.sum(axis=1, keepdims=True)
    A = A ** alpha;  A = A / A.sum(axis=1, keepdims=True)
    phi = (A * np.arange(A.shape[1])).sum(axis=1)
    used_soft = True
except Exception as e:
    band = max(1, int(band_frac * len(real_z)))
    path, _ = dtw_path(
        real_z.reshape(-1,1), syn_z0.reshape(-1,1),
        global_constraint="sakoe_chiba", sakoe_chiba_radius=band
    )
    path_x, path_y = map(np.array, zip(*path))
    phi = np.zeros(len(real_z))
    for i in range(len(real_z)):
        js = path_y[path_x == i]
        phi[i] = np.median(js) if js.size else np.interp(i, path_x, path_y)

# --- Smooth and constrain φ ---
phi_w = phi_window if phi_window % 2 == 1 else phi_window + 1
phi_w = max(5, min(phi_w, len(phi) - (len(phi) % 2 == 0)))
phi_s = savgol_filter(phi, window_length=phi_w, polyorder=3)
phi_s = np.clip(phi_s, 0, len(syn_z0) - 1)
phi_s = np.maximum.accumulate(phi_s)

# --- Interpolation  and robust amplitude handling ---
t_real    = np.arange(len(real_z), dtype=float)
aligned_y = np.interp(t_real, phi_s, syn_z0)

num   = float(np.dot(aligned_y, real_z))
den   = float(np.dot(aligned_y, aligned_y)) + 1e-12
scale = num / den

if not np.isfinite(scale) or abs(scale) < 0.2:
    print(f" Scale too small or invalid ({scale:.4f}) — skipping amplitude scaling")
    aligned_syn_z = zscore(aligned_y)
else:
    aligned_syn_z = zscore(aligned_y * scale)

# --- Metrics ---
soft_after  = soft_dtw(real_z.reshape(-1,1), aligned_syn_z.reshape(-1,1), gamma=gamma)
soft_before = soft_dtw(real_z.reshape(-1,1), syn_z.reshape(-1,1),   gamma=gamma)
corr_before = pearsonr(real_z, syn_z)[0]
corr_after  = pearsonr(real_z, aligned_syn_z)[0]
lag_before  = crosscorr_peak_lag(real_z, syn_z,          maxlag=max_lag)
lag_after   = crosscorr_peak_lag(real_z, aligned_syn_z,  maxlag=max_lag)
spec_before = spectral_similarity(real_z, syn_z)
spec_after  = spectral_similarity(real_z, aligned_syn_z)
acf_before  = acf_similarity(real_z, syn_z)
acf_after   = acf_similarity(real_z, aligned_syn_z)

scorecard = pd.DataFrame({
    "Metric": ["SoftDTW", "Correlation", "Abs Peak Lag", "Spectral Similarity", "ACF Similarity"],
    "Before": [soft_before, corr_before, abs(lag_before), spec_before, acf_before],
    "After":  [soft_after,  corr_after,  abs(lag_after),  spec_after,  acf_after]
})
scorecard["Δ (After - Before)"] = scorecard["After"] - scorecard["Before"]

print("\n=== Alignment Metrics ===")
display(scorecard.round(4))
print(f"Pre-shift lag removed: {lag0}")
print("Real std:", np.std(real_z))
print("Synthetic std:", np.std(syn_z))
print("Aligned synthetic std:", np.std(aligned_syn_z))
print("γ used:", gamma)

# --- φ(i) Mapping Plot ---
plt.figure(figsize=(6,6))
plt.plot(np.arange(len(phi_s)), phi_s, label="Expected Mapping φ(i)", linewidth=1.8)
plt.plot([0, len(phi_s)-1], [0, len(phi_s)-1], 'r--', label="Ideal Mapping y=x", linewidth=1.2, alpha=0.7)
plt.xlabel("Real index (i)")
plt.ylabel("Mapped synthetic index φ(i)")
plt.title("SoftDTW Mapping φ(i)" if used_soft else "Hard-DTW Mapping φ(i)")
plt.legend()
plt.axis("equal")
plt.grid(True, ls="--", alpha=0.6)
plt.tight_layout()
plt.show()

#KDE comparison plot
plt.figure(figsize=(8, 4.5))

sns.kdeplot(real_z, label="Real", linewidth=2)
sns.kdeplot(syn_z, label="Synthetic", linewidth=2)
sns.kdeplot(aligned_syn_z, label="Synthetic (Soft-DTW aligned)", linewidth=2)

plt.title("KDE Comparison (Z-scored Series)")
plt.xlabel("Z-score value")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

#Histogram Comparison Plot
plt.figure(figsize=(8, 4.5))

bins = 30

plt.hist(real_z, bins=bins, density=True, label="Real")
plt.hist(syn_z, bins=bins, density=True, label="Synthetic")
plt.hist(aligned_syn_z, bins=bins, density=True, label="Synthetic (Soft-DTW aligned)")

plt.title("Histogram Comparison (Z-scored Series)")
plt.xlabel("Z-score value")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

#Periodogram Comparison
fr0, Pr0 = periodogram(real_z)
fs0, Ps0 = periodogram(syn_z)
fa0, Pa0 = periodogram(aligned_syn_z)

plt.figure(figsize=(9, 4))
plt.semilogy(fr0, Pr0 + 1e-18, label="Real")
plt.semilogy(fs0, Ps0 + 1e-18, label="Synthetic")
plt.semilogy(fa0, Pa0 + 1e-18, label="Synthetic (Soft-DTW aligned)")

plt.title("Periodogram Comparison (Z-scored Series)")
plt.xlabel("Frequency")
plt.ylabel("Power")
plt.legend()
plt.grid(True, ls="--", alpha=0.6)
plt.tight_layout()
plt.show()

# Compute PSD using Welch's method
fr, Pr = welch(real_z)
fs, Ps = welch(syn_z)
fa, Pa = welch(aligned_syn_z)

# Plot
plt.figure(figsize=(9, 4))
plt.semilogy(fr, Pr, label="Real")
plt.semilogy(fs, Ps, label="Synthetic")
plt.semilogy(fa, Pa, label="Synthetic (Soft-DTW aligned)")

plt.title("Welch PSD Comparison (Z-scored Series)")
plt.xlabel("Frequency")
plt.ylabel("Power Spectral Density (log scale)")
plt.legend()
plt.grid(True, ls="--", alpha=0.6)
plt.tight_layout()
plt.show()

#ARMA model fit and diagnostic
def _safe_scale(y):
    y = np.asarray(y, float).ravel()
    s = y.std(ddof=1)
    return (y - y.mean()) / (s if s > 1e-6 else 1e-6)

def arma_best(y, max_p=3, max_q=3):
    best = (None, (0,0), np.inf)
    for p in range(max_p+1):
        for q in range(max_q+1):
            if p == 0 and q == 0: continue
            try:
                model = ARIMA(y, order=(p,0,q), trend="n").fit(method_kwargs={"warn_convergence": False})
                aic = model.aic
                if np.isfinite(aic) and aic < best[2]:
                    best = (model, (p,q), aic)
            except: continue
    return best  # model, (p,q), aic

def plot_residuals(model, label):
    resid = model.resid
    plt.figure(figsize=(10, 3))
    plt.plot(resid, lw=2)
    plt.axhline(0, color='black', ls='--', lw=1)
    plt.title(f"{label} Residuals")
    plt.xlabel("Time")
    plt.ylabel("Residual")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()

    print(f"\n Residual diagnostics for: {label}")
    print(f"Mean: {resid.mean():.4f} | Std: {resid.std(ddof=1):.4f}")

    try:
        print(f"Shapiro–Wilk p-value: {shapiro(resid)[1]:.4f}")
    except:
        print("Shapiro–Wilk test failed")

    try:
        lb = acorr_ljungbox(resid, lags=[10,20], return_df=True)
        print("Ljung–Box p-values:\n", lb["lb_pvalue"])
    except:
        print("Ljung–Box test failed")

    try:
        print(f"Jarque–Bera p-value: {jarque_bera(resid)[1]:.4f}")
    except:
        print("Jarque–Bera test failed")

# --- Fit ARMA models
real_zs = _safe_scale(real_z)
syn_zs = _safe_scale(syn_z)
aln_zs = _safe_scale(aligned_syn_z)

real_model, pq_r, aic_r = arma_best(real_zs)
syn_model,  pq_s, aic_s = arma_best(syn_zs)
aln_model,  pq_a, aic_a = arma_best(aln_zs)

# --- AIC Table
aic_df = pd.DataFrame({
    "Series": ["Real", "Synthetic", "Synthetic (Soft-DTW aligned)"],
    "ARMA(p,q)": [pq_r, pq_s, pq_a],
    "AIC": [aic_r, aic_s, aic_a]
})
aic_df["ARMA(p,q)"] = aic_df["ARMA(p,q)"].apply(lambda x: f"({x[0]},0,{x[1]})")
aic_df = aic_df.sort_values("AIC").reset_index(drop=True)

print("=== ARMA Model AIC Comparison ===")
display(aic_df)

# --- Print summaries and diagnostics
print("\n--- Real Series ARMA Summary ---")
print(real_model.summary())
plot_residuals(real_model, "Real")

print("\n--- Synthetic Series ARMA Summary ---")
print(syn_model.summary())
plot_residuals(syn_model, "Synthetic")

print("\n--- Aligned Synthetic Series ARMA Summary ---")
print(aln_model.summary())
plot_residuals(aln_model, "Synthetic (Soft-DTW aligned)")