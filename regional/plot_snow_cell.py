"""Plot one cell state of the regional LSTM against SWE in several catchments.

Usage: python plot_snow_cell.py <weights_file.pt> <cell> <out.png> <gauge> [<gauge> ...]
Prepared with the assistance of Claude (Anthropic).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import regional_model as rm

torch.set_num_threads(7)
wfile, cell, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
gauges = [int(g) for g in sys.argv[4:]]
HERE = Path(__file__).resolve().parent
GREEN, RED, INK = "#1B9E77", "#E4003C", "#222222"
plt.rcParams.update({"font.size": 11})
import pandas as pd
attrs = pd.read_csv(HERE.parent / "data" / "attributes.csv", index_col="gauge_id")
models = rm.load_models(wfile)

fig, axes = plt.subplots(len(gauges), 1, figsize=(10, 2.4 * len(gauges)), sharex=True)
for ax, g in zip(np.atleast_1d(axes), gauges):
    df, stat = rm.load_catchment(HERE.parent / "data", g)
    d = df.loc["2008-10-01":"2020-09-30"]
    _, c = rm.predict(models, d, stat, return_states=True)
    keep = np.asarray(d.index >= "2009-10-01")
    swe, cs, dates = d["SWE"].values[keep], c[keep, cell], d.index[keep]
    ok = ~np.isnan(swe)
    r = np.corrcoef(cs[ok], swe[ok])[0, 1]
    sign = np.sign(r)
    ax.fill_between(dates, swe, color=GREEN, alpha=0.45, lw=0)
    ax.set_ylabel("SWE (mm)")
    ax2 = ax.twinx()
    ax2.plot(dates, sign * cs, color=RED, lw=1)
    ax2.set_ylabel(f"c{cell} (-)" + (" sign flipped" if sign < 0 else ""), color=RED)
    name = f"{g} {attrs.river[g]} at {attrs.name[g]}, mean elevation {attrs.elev_mean[g]:.0f} m"
    ax.set_title(f"{name}: r = {abs(r):.2f}", fontsize=10.5, color=INK, loc="left")
fig.suptitle(f"Cell state {cell} (red) and SWE from the SLF (green), test period", color=INK)
fig.tight_layout()
fig.savefig(out, dpi=150)
print("written", out)
