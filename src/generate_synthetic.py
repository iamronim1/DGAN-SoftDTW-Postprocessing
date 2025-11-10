
import numpy as np
import pandas as pd

def generate_ar1(n=500, phi=0.8, sigma=1.0, seed=42, name="AR1_Series"):
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=float)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0.0, sigma)
    return pd.Series(x, name=name)

def from_csv(path: str):
    df = pd.read_csv(path)
    tmp = df.apply(pd.to_numeric, errors="coerce")
    numeric_cols = [c for c in tmp.columns if pd.api.types.is_numeric_dtype(tmp[c])]
    if not numeric_cols:
        raise ValueError("No numeric column found in CSV.")
    s = pd.to_numeric(df[numeric_cols[0]], errors="coerce").dropna().reset_index(drop=True)
    return s.rename(numeric_cols[0])

def generate_with_dgan(train_csv: str, config_json: str, n_samples: int = 1, value_col: str = None, random_state: int = 123):
    # Train DoppelGANger on a CSV and generate synthetic sequences.
    import json
    from gretel_synthetics.timeseries_dgan.config import DGANConfig
    from gretel_synthetics.timeseries_dgan.dgan import DGAN

    with open(config_json, "r") as fh:
        cfg = DGANConfig.from_dict(json.load(fh))

    df = pd.read_csv(train_csv)
    if value_col is not None and value_col in df.columns:
        df = df[[value_col]]

    model = DGAN(cfg)
    model.train(df, random_state=random_state)
    syn_list = model.generate(n_samples=n_samples, random_state=random_state)

    out = []
    for s in syn_list:
        if isinstance(s, pd.DataFrame):
            tmp = s.apply(pd.to_numeric, errors="coerce")
            num_cols = [c for c in tmp.columns if pd.api.types.is_numeric_dtype(tmp[c])]
            if not num_cols:
                raise ValueError("DGAN output has no numeric column.")
            out.append(tmp[num_cols[0]].dropna().reset_index(drop=True))
        elif isinstance(s, pd.Series):
            out.append(pd.to_numeric(s, errors="coerce").dropna().reset_index(drop=True))
        else:
            arr = np.asarray(s).astype(float).ravel()
            out.append(pd.Series(arr).dropna().reset_index(drop=True))
    return out[0] if n_samples == 1 else out
