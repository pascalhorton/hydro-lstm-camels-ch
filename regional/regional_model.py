"""Apply the pre-trained regional LSTM (trained on CAMELS-CH) to one catchment.

Example:
    import regional_model as rm
    models = rm.load_models("weights")                    # one or several .pt files (ensemble)
    df = rm.read_timeseries(camels_dir, 2263)              # inputs, Q and SWE
    stat = rm.catchment_attributes(camels_dir, 2263, df)   # static attributes
    sim = rm.predict(models, df, stat)                     # simulated Q (mm/d), one column per model

Model: Kratzert et al. (2019), doi:10.5194/hess-23-5089-2019 (LSTM with static attributes).
Data: Höge et al. (2023), doi:10.5194/essd-15-5755-2023.
Prepared with the assistance of Claude (Anthropic).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from regional_data import read_timeseries, climate_indices, static_attributes, DYN_NAMES, STATIC_NAMES


class RegionalLSTM(nn.Module):
    """One LSTM layer; the static attributes are appended to the daily inputs at every time step."""

    def __init__(self, n_dyn, n_stat, hidden, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn + n_stat, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_dyn, x_stat, return_states=False):
        x = torch.cat([x_dyn, x_stat[:, None, :].expand(-1, x_dyn.shape[1], -1)], dim=2)
        h, (h_last, c_last) = self.lstm(x)
        y = self.head(self.drop(h))[..., 0]
        if return_states:
            return y, c_last[0]
        return y


def load_models(folder_or_file):
    """Load one model (.pt file) or all .pt files of a folder (ensemble)."""
    p = Path(folder_or_file)
    files = sorted(p.glob("*.pt")) if p.is_dir() else [p]
    models = []
    for f in files:
        ck = torch.load(f, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        m = RegionalLSTM(len(cfg["dyn_names"]), len(cfg["static_names"]), cfg["hidden"], cfg["dropout"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        m.cfg = cfg
        models.append(m)
    return models


def load_catchment(source, gauge):
    """Load the exported inputs (see export_inputs.py) of one catchment from a folder or a URL.
    Returns the daily DataFrame (P, Tmin, Tmean, Tmax, PET, Q, SWE) and the static attributes."""
    source = str(source).rstrip("/\\")
    sep = "/" if source.startswith("http") else "\\" if "\\" in source else "/"
    df = pd.read_csv(f"{source}{sep}CAMELS_CH_{gauge}.csv.gz", parse_dates=["date"], index_col="date")
    attrs = pd.read_csv(f"{source}{sep}attributes.csv", index_col="gauge_id")
    return df, attrs.loc[int(gauge), STATIC_NAMES]


def catchment_attributes(camels_dir, gauge, df):
    """Static attributes of one CAMELS-CH catchment, computed as for training."""
    clim = pd.DataFrame({gauge: climate_indices(df)}).T
    return static_attributes(camels_dir, [gauge], clim).iloc[0]


def predict(models, df, stat, seq_len=365, return_states=False, batch=512):
    """Sequence-to-one prediction: Q(t) from the `seq_len` days ending at t, states starting at zero.

    df: daily DataFrame with the columns of DYN_NAMES. stat: Series with STATIC_NAMES.
    Returns a DataFrame of simulated Q (mm/d), one column per model, and optionally the cell
    states of the first model (array days x units)."""
    out, states = {}, None
    for k, m in enumerate(models):
        cfg = m.cfg
        xd = ((df[cfg["dyn_names"]].values - np.array(cfg["x_mu"])) / np.array(cfg["x_sd"])).astype(np.float32)
        xs = ((stat[cfg["static_names"]].values.astype(float) - np.array(cfg["s_mu"])) / np.array(cfg["s_sd"]))
        xs = torch.tensor(xs, dtype=torch.float32)
        ok = ~np.isnan(xd).any(axis=1)
        valid = np.array([t >= seq_len - 1 and ok[t - seq_len + 1:t + 1].all() for t in range(len(df))])
        ix = np.where(valid)[0]
        y = np.full(len(df), np.nan)
        cs = np.full((len(df), cfg["hidden"]), np.nan) if (return_states and k == 0) else None
        with torch.no_grad():
            for j in range(0, len(ix), batch):
                part = ix[j:j + batch]
                xb = torch.from_numpy(np.stack([xd[t - seq_len + 1:t + 1] for t in part]))
                yy, cc = m(xb, xs[None, :].expand(len(part), -1), return_states=True)
                y[part] = yy[:, -1].numpy() * cfg["q_sd"] + cfg["q_mu"]
                if cs is not None:
                    cs[part] = cc.numpy()
        out[f"model_{k + 1}"] = y
        if cs is not None:
            states = cs
    res = pd.DataFrame(out, index=df.index)
    return (res, states) if return_states else res


def predict_blocks(models, df, stat, start, end, spin=365, block=365):
    """Fast prediction for a period: blocks of `block` days, each preceded by `spin` days of spin-up
    (as in training). Gives nearly the same result as predict() at a fraction of the cost."""
    t = np.where((df.index >= start) & (df.index <= end))[0]
    t = t[t >= spin]
    out = {}
    for k, m in enumerate(models):
        cfg = m.cfg
        xd = np.nan_to_num((df[cfg["dyn_names"]].values - np.array(cfg["x_mu"])) / np.array(cfg["x_sd"])).astype(np.float32)
        xs = torch.tensor((stat[cfg["static_names"]].values.astype(float) - np.array(cfg["s_mu"])) / np.array(cfg["s_sd"]),
                          dtype=torch.float32)
        y = np.full(len(df), np.nan)
        with torch.no_grad():
            for j in range(0, len(t), block):
                part = t[j:j + block]
                xb = torch.from_numpy(xd[part[0] - spin:part[-1] + 1])[None]
                y[part] = m(xb, xs[None])[0, -len(part):].numpy() * cfg["q_sd"] + cfg["q_mu"]
        out[f"model_{k + 1}"] = y
    return pd.DataFrame(out, index=df.index)


def nse(sim, obs):
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    m = ~np.isnan(sim) & ~np.isnan(obs)
    return 1 - np.sum((sim[m] - obs[m]) ** 2) / np.sum((obs[m] - obs[m].mean()) ** 2)
