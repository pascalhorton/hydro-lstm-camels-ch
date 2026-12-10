"""Evaluate saved regional LSTM weights on all catchments, through the same code path as for students
(read CAMELS-CH files -> attributes -> regional_model.predict_blocks).

Usage: python evaluate_regional.py <camels_ch_dir> <weights_folder> <out_folder>
Writes nse_test.csv (per catchment: each model, ensemble mean, PREVAH) and figures.
Prepared with the assistance of Claude (Anthropic).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import regional_model as rm
import regional_data as rd

torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 14)
camels_dir, wdir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
BLUE, RED, GREEN, AMBER, INK, MUTED = "#1F77B4", "#E4003C", "#1B9E77", "#C7880A", "#222222", "#6E6E6E"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})

models = rm.load_models(wdir)
basins = pd.read_csv(HERE / "basins.csv", index_col="gauge_id")
attrs_ref = pd.read_csv(HERE / "static_attributes_raw.csv", index_col=0)
topo = rd.read_attribute_file(camels_dir, "topographic")


def kge(s, o):
    m = ~np.isnan(s) & ~np.isnan(o)
    s, o = s[m], o[m]
    r = np.corrcoef(s, o)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


rows, keep = [], {}
for g in basins.index:
    df = rd.read_timeseries(camels_dir, g)
    stat = rm.catchment_attributes(camels_dir, g, df)
    assert np.allclose(stat.values, attrs_ref.loc[g].values, rtol=1e-3, atol=1e-3), g
    sim = rm.predict_blocks(models, df, stat, *rd.TEST)
    ens = sim.mean(axis=1)
    te = (df.index >= rd.TEST[0]) & (df.index <= rd.TEST[1])
    o = df["Q"].values[te]
    if np.sum(~np.isnan(o)) < 365:
        continue
    prevah = pd.read_csv(Path(camels_dir) / "timeseries" / "simulation_based" / f"CAMELS_CH_sim_based_{g}.csv",
                         parse_dates=["date"], index_col="date")["discharge_spec_sim(mm/d)"].reindex(df.index).values[te]
    r = dict(gauge_id=g, trained=basins.train_basin[g], lon=topo.gauge_lon[g], lat=topo.gauge_lat[g],
             nse_ens=rm.nse(ens.values[te], o), kge_ens=kge(ens.values[te], o),
             nse_prevah=rm.nse(prevah, o), kge_prevah=kge(prevah, o))
    for c in sim.columns:
        r[f"nse_{c}"] = rm.nse(sim[c].values[te], o)
    rows.append(r)
    if g in (2263, 2355, 2009, 2034):
        keep[g] = pd.DataFrame({"Q_obs": df["Q"], "Q_lstm": ens, "SWE": df["SWE"], "P": df["P"]})[te]
    print(g, f"{r['nse_ens']:.2f}", end="  ", flush=True)

res = pd.DataFrame(rows).set_index("gauge_id")
res.round(4).to_csv(out / "nse_test.csv")
tr = res[res.trained]
print("\n\nTest period 2009-10-01 to 2020-09-30")
print(f"Trained catchments (n={len(tr)}): median NSE ensemble {tr.nse_ens.median():.3f}, "
      f"single models {[round(tr[c].median(), 3) for c in tr.columns if c.startswith('nse_model')]}, "
      f"PREVAH {tr.nse_prevah.median():.3f}; median KGE ensemble {tr.kge_ens.median():.3f}, PREVAH {tr.kge_prevah.median():.3f}")
nt = res[~res.trained]
print(f"Catchments not used in training (n={len(nt)}): median NSE ensemble {nt.nse_ens.median():.3f}, PREVAH {nt.nse_prevah.median():.3f}")
print(f"Share of trained catchments with NSE > 0.7: {(tr.nse_ens > 0.7).mean():.2f}; below 0: {(tr.nse_ens < 0).sum()}")

# Figure 1: distribution of test NSE
fig, ax = plt.subplots(figsize=(6.5, 4.5))
cv_file = out / "cv_ungauged.csv"
curves = [(tr["nse_ens"], f"Regional LSTM, ensemble of {len(models)}", BLUE)]
if cv_file.exists():
    curves.append((pd.read_csv(cv_file, index_col="gauge_id")["nse_ungauged"],
                   "Regional LSTM, catchment left out", GREEN))
curves.append((tr["nse_prevah"], "PREVAH (CAMELS-CH simulation)", AMBER))
for vals, lab, colr in curves:
    v = np.sort(vals.dropna().clip(lower=-1).values)
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=colr, lw=2, label=f"{lab} (median {np.median(v):.2f})")
ax.set_xlim(-0.5, 1); ax.set_xlabel("NSE, test period 2009-2020 (-)"); ax.set_ylabel("Fraction of catchments (-)")
ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.grid(alpha=0.3)
ax.set_title(f"{len(tr)} CAMELS-CH catchments with test data", color=INK)
fig.tight_layout(); fig.savefig(out / "nse_cdf.png", dpi=150); plt.close(fig)

# Figure 2: map of test NSE
fig, ax = plt.subplots(figsize=(8, 5))
t_ = res[res.trained]; n_ = res[~res.trained]
sc = ax.scatter(t_.lon, t_.lat, c=t_.nse_ens.clip(0, 1), cmap="viridis", vmin=0, vmax=1, s=30,
                edgecolor=INK, linewidth=0.5, label="Used in training")
ax.scatter(n_.lon, n_.lat, c=n_.nse_ens.clip(0, 1), cmap="viridis", vmin=0, vmax=1, s=55, marker="D",
           edgecolor=RED, linewidth=1.2, label="Not used in training")
fig.colorbar(sc, ax=ax, label="NSE, test period (-), values < 0 shown as 0")
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_aspect(1 / np.cos(np.radians(46.8)))
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(); fig.savefig(out / "nse_map.png", dpi=150); plt.close(fig)

# Figure 3: hydrographs of example catchments (two water years)
for g, k in keep.items():
    k = k.loc["2013-10-01":"2015-09-30"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    ax[0].plot(k.index, k.Q_obs, color=INK, lw=1.2, label="Observed")
    ax[0].plot(k.index, k.Q_lstm, color=BLUE, lw=1.2, label="Regional LSTM")
    ax[0].set_ylabel("Q (mm/d)"); ax[0].legend(frameon=False)
    ax[0].set_title(f"{g} {topo.water_body_name[g]} at {topo.gauge_name[g]}, test NSE {res.nse_ens[g]:.2f}".replace("_", " "),
                    color=INK, fontsize=11)
    ax[1].fill_between(k.index, k.SWE, color=GREEN, alpha=0.5, lw=0)
    ax[1].set_ylabel("SWE (mm)")
    fig.tight_layout(); fig.savefig(out / f"hydrograph_{g}.png", dpi=150); plt.close(fig)
print("figures written to", out)
