
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import periodogram, welch
from statsmodels.tsa.stattools import acf

def _ensure_dir(out_dir):
    os.makedirs(out_dir, exist_ok=True)

def plot_distribution(real, syn, aligned, out_dir="results"):
    _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(8,4))
    for data, label in [(real, "Real"), (syn, "Synthetic"), (aligned, "Aligned")]:
        x = np.asarray(data, float)
        ax.hist(x, bins=40, alpha=0.35, density=True, label=f"{label} hist")
        try:
            kde = gaussian_kde(x[~np.isnan(x)])
            xs = np.linspace(np.nanmin(x), np.nanmax(x), 400)
            ax.plot(xs, kde(xs), linewidth=2, label=f"{label} KDE")
        except Exception:
            pass
    ax.set_title("Distribution (Hist + KDE)")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "distribution_hist_kde.png"), dpi=180)
    plt.close(fig)

def plot_periodogram(real, syn, aligned, out_dir="results"):
    _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(8,4))
    for data, label in [(real, "Real"), (syn, "Synthetic"), (aligned, "Aligned")]:
        f, Pxx = periodogram(np.asarray(data, float))
        ax.plot(f, Pxx, linewidth=1.5, label=label)
    ax.set_xlabel("Frequency"); ax.set_ylabel("Power"); ax.set_title("Periodogram")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "periodogram.png"), dpi=180)
    plt.close(fig)

def plot_welch_psd(real, syn, aligned, out_dir="results"):
    _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(8,4))
    for data, label in [(real, "Real"), (syn, "Synthetic"), (aligned, "Aligned")]:
        f, Pxx = welch(np.asarray(data, float))
        ax.semilogy(f, Pxx, linewidth=1.5, label=label)
    ax.set_xlabel("Frequency"); ax.set_ylabel("PSD (Welch)"); ax.set_title("Welch Power Spectral Density")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "welch_psd.png"), dpi=180)
    plt.close(fig)

def plot_acf_series(real, syn, aligned, nlags=40, out_dir="results"):
    _ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(8,4))
    for data, label in [(real, "Real"), (syn, "Synthetic"), (aligned, "Aligned")]:
        ac = acf(np.asarray(data, float), nlags=nlags, fft=True)
        ax.plot(range(len(ac)), ac, label=label)
    ax.set_xlabel("Lag"); ax.set_ylabel("ACF"); ax.set_title("Autocorrelation (ACF)")
    ax.axhline(0, color="k", linewidth=1); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "acf_plot.png"), dpi=180)
    plt.close(fig)
