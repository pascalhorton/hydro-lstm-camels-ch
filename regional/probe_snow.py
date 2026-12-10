"""Look for snow-like cell states in the regional LSTM (first model of the ensemble).

For catchments with SWE data, the cell states at the last step of each 365-day sequence (test period)
are correlated with SWE. Following Lees et al. (2022), doi:10.5194/hess-26-3079-2022, a linear
regression from all cell states to SWE is also fitted (2009-2015) and evaluated (2015-2020).

Usage: python probe_snow.py <camels_ch_dir> <weights_folder> <out_folder> [gauges ...]
Prepared with the assistance of Claude (Anthropic).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import regional_model as rm
import regional_data as rd

torch.set_num_threads(3)
camels_dir, wdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
model = rm.load_models(wdir)[:1]
attrs = pd.read_csv(HERE / "static_attributes_raw.csv", index_col=0)
basins = pd.read_csv(HERE / "basins.csv", index_col=0)
if len(sys.argv) > 4:
    gauges = [int(g) for g in sys.argv[4:]]
else:  # snow-dominated catchments (frac_snow > 0.35) used in training
    gauges = list(attrs.index[(attrs.frac_snow > 0.35) & basins.train_basin.reindex(attrs.index).values])

rows, per_cell = [], []
for g in gauges:
    df = rd.read_timeseries(camels_dir, g)
    d = df.loc["2008-10-01":rd.TEST[1]]
    stat = rm.catchment_attributes(camels_dir, g, df)
    sim, c = rm.predict(model, d, stat, return_states=True)
    te = np.asarray(d.index >= rd.TEST[0])
    swe = d["SWE"].values[te]; c = c[te]
    m = ~np.isnan(swe) & ~np.isnan(c).any(axis=1)
    if m.sum() < 730 or np.nanmax(swe) < 20:
        continue
    corr = np.array([np.corrcoef(c[m, j], swe[m])[0, 1] for j in range(c.shape[1])])
    j = int(np.nanargmax(np.abs(corr)))
    cut = np.asarray(d.index[te] < "2015-10-01")
    A = np.c_[c, np.ones(len(c))]
    fit, ev = m & cut, m & ~cut
    w, *_ = np.linalg.lstsq(A[fit], swe[fit], rcond=None)
    pr = A[ev] @ w
    r2 = 1 - np.sum((pr - swe[ev]) ** 2) / np.sum((swe[ev] - swe[ev].mean()) ** 2)
    rows.append(dict(gauge_id=g, frac_snow=attrs.frac_snow[g], elev_mean=attrs.elev_mean[g], best_cell=j,
                     best_corr=corr[j], probe_r2=r2, nse=rm.nse(sim.values[te, 0], d.Q.values[te])))
    per_cell.append(pd.Series(corr, name=g))
    print(rows[-1], flush=True)

res = pd.DataFrame(rows).set_index("gauge_id")
res.round(3).to_csv(out / "snow_probe.csv")
pc = pd.DataFrame(per_cell)
pc.round(3).to_csv(out / "snow_corr_per_cell.csv")
print(res.describe().round(3))
print("Most frequent best cells:", res.best_cell.value_counts().head(5).to_dict())
print("Cells with the highest median |r| across catchments:", pc.abs().median().sort_values(ascending=False).head(5).round(3).to_dict())
