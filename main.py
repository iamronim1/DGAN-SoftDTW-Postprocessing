
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.generate_synthetic import generate_ar1, from_csv
from src.align_softdtw import _soft_alignment_path, warp_by_alignment
from src.evaluate_alignment import zscore as zscore_eval, scorecard, spectral_similarity_original, acf_similarity_original
from src.model_arma import arma_best, residual_diagnostics, plot_residuals
from src.utils import zscore, smooth_phi
from src.surrogates import fit_and_simulate_arma

try:
    from src.original_compat import ORIG_DGAN as ORIG_DGAN
    from src.original_compat import ORIG_DGANConfig as ORIG_DGANConfig
    HAS_ORIG_DGAN = True
except Exception:
    HAS_ORIG_DGAN = False

def load_series(real_path=None, demo=False, real_only=False, use_dgan=False, dgan_train_csv=None, dgan_config=None, dgan_samples=1, dgan_value_col=None):
    if demo:
        real = generate_ar1(n=600, phi=0.85, sigma=1.0, seed=1, name="real")
        syn  = generate_ar1(n=600, phi=0.65, sigma=1.0, seed=2, name="syn")
        return real, syn
    if use_dgan:
        if not (real_path and dgan_train_csv and dgan_config):
            raise ValueError("--use-dgan requires --real, --dgan-train-csv, and --dgan-config")
        real = from_csv(real_path)
        if HAS_ORIG_DGAN:
            import json
            cfg = ORIG_DGANConfig.from_dict(json.load(open(dgan_config))) if hasattr(ORIG_DGANConfig, 'from_dict') else ORIG_DGANConfig.from_json(dgan_config)
            train_df = pd.read_csv(dgan_train_csv)
            dgan = ORIG_DGAN(cfg)
            dgan.train(train_df)
            syn_list = dgan.generate(n_samples=dgan_samples)
            if isinstance(syn_list, list) and len(syn_list) > 0:
                syn = syn_list[0] if not isinstance(syn_list[0], (list, tuple)) else syn_list[0][0]
                syn = pd.Series(np.asarray(syn).ravel()).reset_index(drop=True)
            else:
                raise ValueError("Original DGAN generate() returned empty output.")
        else:
            from src.generate_synthetic import generate_with_dgan
            syn = generate_with_dgan(dgan_train_csv, dgan_config, n_samples=1, value_col=dgan_value_col)
        return real, syn
    if real_only:
        if not real_path:
            raise ValueError("--real-only requires --real <path> to a univariate CSV.")
        real = from_csv(real_path)
        sim, order, aic = fit_and_simulate_arma(real.values, pmax=3, qmax=3, n_sims=len(real), seed=123)
        syn = pd.Series(sim, name="arma_surrogate")
        return real, syn
    raise ValueError("Provide one of: --demo, --use-dgan, or --real-only (with --real).")

def align_and_evaluate(real, syn, gamma=0.25, phi_window=9, out_dir="results"):
    real_z = zscore(real.values); syn_z = zscore(syn.values)
    cost, alignment = _soft_alignment_path(real_z, syn_z, gamma=gamma)
    aligned, phi = warp_by_alignment(syn_z, alignment, n_out=len(real_z))
    phi_s = smooth_phi(phi, window=phi_window)

    sc = scorecard(real_z, syn_z, aligned, gamma=gamma)
    os.makedirs(out_dir, exist_ok=True)
    sc.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    plt.figure(figsize=(6,6))
    plt.plot(np.arange(len(phi_s)), phi_s, linewidth=2, label="Expected Mapping φ(i)")
    plt.plot([0, len(phi_s)-1], [0, len(phi_s)-1], linestyle="--", label="Ideal y=x", alpha=0.7)
    plt.xlabel("i"); plt.ylabel("φ(i)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "alignment_phi.png"), dpi=180); plt.close()

    plt.figure(figsize=(9,4))
    plt.plot(real_z, label="Real (z)")
    plt.plot(syn_z, label="Synthetic (z)", alpha=0.6)
    plt.plot(aligned, label="Aligned Synthetic (z)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "series_before_after.png"), dpi=180); plt.close()

    real_model, pq_r, aic_r = arma_best(real_z)
    syn_model,  pq_s, aic_s = arma_best(syn_z)
    aln_model,  pq_a, aic_a = arma_best(aligned)

    aic_df = pd.DataFrame({"Series": ["Real", "Synthetic", "Aligned"], "(p,q)": [str(pq_r), str(pq_s), str(pq_a)], "AIC": [aic_r, aic_s, aic_a]})
    aic_df.to_csv(os.path.join(out_dir, "arma_aic.csv"), index=False)

    from src.model_arma import residual_diagnostics, plot_residuals
    diag = pd.DataFrame([
        residual_diagnostics(real_model, "Real"),
        residual_diagnostics(syn_model,  "Synthetic"),
        residual_diagnostics(aln_model,  "Aligned"),
    ])
    diag.to_csv(os.path.join(out_dir, "residual_diagnostics.csv"), index=False)

    plot_residuals(real_model, "Real", out_dir=out_dir)
    plot_residuals(syn_model,  "Synthetic", out_dir=out_dir)
    plot_residuals(aln_model,  "Aligned", out_dir=out_dir)

    from src.plots import plot_distribution, plot_periodogram, plot_welch_psd, plot_acf_series
    plot_distribution(real_z, syn_z, aligned, out_dir=out_dir)
    plot_periodogram(real_z, syn_z, aligned, out_dir=out_dir)
    plot_welch_psd(real_z, syn_z, aligned, out_dir=out_dir)
    plot_acf_series(real_z, syn_z, aligned, nlags=40, out_dir=out_dir)

    return sc, aic_df, diag

def main():
    ap = argparse.ArgumentParser(description="Soft-DTW post-processing for synthetic time series (single-input pipeline)")
    ap.add_argument("--real", type=str, default=None, help="Path to real series CSV (single numeric column)")
    ap.add_argument("--demo", action="store_true", help="Run demo with simulated AR(1) series")
    ap.add_argument("--real-only", action="store_true", help="Use a single real series and auto-generate synthetic via ARMA surrogate")
    ap.add_argument("--use-dgan", action="store_true", help="Use DoppelGANger to generate synthetic sequences")
    ap.add_argument("--dgan-train-csv", type=str, default=None, help="Training CSV for DGAN")
    ap.add_argument("--dgan-config", type=str, default=None, help="Path to Gretel DGAN config JSON")
    ap.add_argument("--dgan-samples", type=int, default=1, help="Number of synthetic sequences to generate")
    ap.add_argument("--dgan-value-col", type=str, default=None, help="Column name to use for univariate extraction")
    ap.add_argument("--gamma", type=float, default=0.25, help="Soft-DTW smoothing parameter (γ)")
    ap.add_argument("--phi-window", type=int, default=9, help="Savitzky–Golay window for φ smoothing (odd)")
    ap.add_argument("--use-original", action="store_true", help="Use exact functions from original script when available")
    ap.add_argument("--out", type=str, default="results", help="Output directory")
    args = ap.parse_args()

    real, syn = load_series(args.real, args.demo, args.real_only, args.use_dgan, args.dgan_train_csv, args.dgan_config, args.dgan_samples, args.dgan_value_col)
    sc, aic_df, diag = align_and_evaluate(real, syn, gamma=args.gamma, phi_window=args.phi_window, out_dir=args.out)

    print("\n=== Alignment Metrics ===")
    print(sc.round(4).to_string(index=False))
    print("\n=== ARMA AIC Comparison ===")
    print(aic_df.round(4).to_string(index=False))
    print("\n=== Residual Diagnostics (p-values) ===")
    print(diag.to_string(index=False))

    if args.use_original:
        try:
            from src.evaluate_alignment import zscore
            spec_o = spectral_similarity_original(zscore(real.values), zscore(syn.values))
            acf_o  = acf_similarity_original(zscore(real.values), zscore(syn.values), nlags=40)
            with open(os.path.join(args.out, "metrics_original_parity.txt"), "w") as fh:
                fh.write(f"Spectral Similarity (original): {spec_o}\n")
                fh.write(f"ACF Similarity (original): {acf_o}\n")
        except Exception as e:
            with open(os.path.join(args.out, "metrics_original_parity.txt"), "w") as fh:
                fh.write(f"Original metrics unavailable: {e}\n")

if __name__ == "__main__":
    main()
