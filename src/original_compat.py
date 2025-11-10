
# Re-export user's original functions & classes when available
try:
    from .original_impl import (
        fold_back,
        crosscorr_peak_lag,
        soft_alignment_cost_matrix,
        spectral_similarity,
        acf_similarity,
        _safe_scale,
        arma_best,
        plot_residuals,
        DGAN as ORIG_DGAN,
        DGANConfig as ORIG_DGANConfig
    )
    HAS_ORIGINAL = True
except Exception as e:
    HAS_ORIGINAL = False
