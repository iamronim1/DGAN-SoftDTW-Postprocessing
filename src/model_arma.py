
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import shapiro, jarque_bera

def _safe_scale(x):
    x = np.asarray(x, float)
    s = x.std(ddof=0)
    return (x - x.mean()) / (s if s > 0 else 1.0)

def arma_best(x, pmax=3, qmax=3):
    x = _safe_scale(x)
    best = None; best_aic = np.inf; best_model = None
    for p in range(pmax + 1):
        for q in range(qmax + 1):
            if p == 0 and q == 0:
                continue
            try:
                m = ARIMA(x, order=(p,0,q)).fit(method='statespace', disp=0)
                if m.aic < best_aic:
                    best_aic = m.aic; best = (p, q); best_model = m
            except Exception:
                continue
    if best_model is None:
        m = ARIMA(x, order=(1,0,0)).fit(method='statespace', disp=0)
        return m, (1,0), m.aic
    return best_model, best, best_aic

def residual_diagnostics(model, label="Series"):
    resid = np.asarray(model.resid, float)
    out = {"label": label}
    try: out["shapiro_p"] = float(shapiro(resid)[1])
    except Exception: out["shapiro_p"] = None
    try:
        lb = acorr_ljungbox(resid, lags=[10,20], return_df=True)
        out["lb_p_10"] = float(lb["lb_pvalue"].iloc[0]); out["lb_p_20"] = float(lb["lb_pvalue"].iloc[1])
    except Exception:
        out["lb_p_10"] = out["lb_p_20"] = None
    try: _, jb_p = jarque_bera(resid); out["jb_p"] = float(jb_p)
    except Exception: out["jb_p"] = None
    return out

def plot_residuals(model, label, out_dir="results"):
    resid = np.asarray(model.resid, float)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(resid, linewidth=1)
    ax.axhline(0, linestyle="--", alpha=0.6)
    ax.set_title(f"Residuals: {label}")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"residuals_{label.replace(' ','_').lower()}.png"), dpi=180)
    plt.close(fig)
