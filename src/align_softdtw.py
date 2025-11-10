
import numpy as np
from tslearn.metrics import soft_dtw, soft_dtw_alignment

def _soft_alignment_path(x, y, gamma=0.25):
    xs = np.asarray(x, dtype=float).reshape(-1, 1)
    ys = np.asarray(y, dtype=float).reshape(-1, 1)
    cost = float(soft_dtw(xs, ys, gamma=gamma))
    try:
        alignment, _grad = soft_dtw_alignment(xs, ys, gamma=gamma)
    except TypeError:
        alignment = soft_dtw_alignment(xs, ys, gamma=gamma)
    return cost, np.asarray(alignment, dtype=int)

def warp_by_alignment(y, alignment, n_out):
    y = np.asarray(y, dtype=float)
    i_idx = alignment[:, 0]
    j_idx = alignment[:, 1]
    phi = np.zeros(n_out, dtype=int)
    for i in range(n_out):
        mask = (i_idx == i)
        if np.any(mask):
            phi[i] = int(np.median(j_idx[mask]))
        else:
            phi[i] = min(i, len(y) - 1)
    return y[np.clip(phi, 0, len(y) - 1)], phi

try:
    from .original_compat import soft_alignment_cost_matrix as original_soft_alignment_cost_matrix
    def soft_alignment_cost_matrix(x, y, gamma=0.25):
        return original_soft_alignment_cost_matrix(x, y, gamma)
except Exception:
    def soft_alignment_cost_matrix(x, y, gamma=0.25):
        xs = np.asarray(x, float).reshape(-1,1)
        ys = np.asarray(y, float).reshape(-1,1)
        c = float(soft_dtw(xs, ys, gamma=gamma))
        return c, None
