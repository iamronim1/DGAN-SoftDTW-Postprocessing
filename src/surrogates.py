
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

def fit_and_simulate_arma(real, pmax=3, qmax=3, n_sims=None, seed=123):
    real = np.asarray(real, float)
    n = len(real) if n_sims is None else int(n_sims)
    best_aic = np.inf; best_order = None; best_model = None
    for p in range(pmax + 1):
        for q in range(qmax + 1):
            if p == 0 and q == 0:
                continue
            try:
                m = ARIMA(real, order=(p,0,q)).fit(method='statespace', disp=0)
                if m.aic < best_aic:
                    best_aic = m.aic; best_order = (p,0,q); best_model = m
            except Exception:
                continue
    if best_model is None:
        best_order = (1,0,0); best_model = ARIMA(real, order=best_order).fit(method='statespace', disp=0)
    import numpy as np
    rng = np.random.default_rng(seed)
    sim = best_model.simulate(nsample=n, random_state=rng)
    return np.asarray(sim, float), best_order, best_aic
