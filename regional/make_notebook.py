"""Build apply_regional_lstm.ipynb (example: apply the pre-trained regional LSTM to one catchment)."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Applying a pre-trained regional LSTM to a Swiss catchment

This notebook applies an LSTM that was trained on 215 catchments of CAMELS-CH at once (a *regional*
model). Besides the daily meteorological inputs, the model receives a set of static catchment attributes
(climate, topography, land cover, soils, geology, glaciers, reservoirs) at every time step. This is how
one network can represent catchments with very different behaviour (Kratzert et al., 2019,
doi:10.5194/hess-23-5089-2019).

You do not train anything here: the weights are loaded from files. Choose a catchment, run the model,
and look at the simulated discharge and at the cell states.

- Inputs (daily): precipitation, Tmin, Tmean, Tmax, PET (PREVAH simulation).
- Target: specific discharge (mm/d).
- Training 1981-10-01 to 2005-09-30, validation 2005-10-01 to 2009-09-30, test 2009-10-01 to 2020-09-30.
- Ensemble of several models trained with different random seeds; the ensemble mean is used.

Data: CAMELS-CH v0.9, Höge et al. (2023), ESSD 15, 5755-5784, doi:10.5194/essd-15-5755-2023
(licence CC BY 4.0)."""),
md("## Setup"),
code("""import sys, os
from pathlib import Path

REPO_URL = "https://github.com/pascalhorton/hydro-lstm-camels-ch"

if "google.colab" in sys.modules:
    if not Path("repo").exists():
        os.system(f"git clone --depth 1 {REPO_URL} repo")
    ROOT = Path("repo/regional")
    DATA = Path("repo/data")
else:
    ROOT = Path(".")          # run from the folder containing this notebook
    DATA = Path("../data")    # daily inputs and attributes of all catchments
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import regional_model as rm

torch.set_num_threads(2)
BLUE, RED, GREEN, AMBER, INK, MUTED = "#1F77B4", "#E4003C", "#1B9E77", "#C7880A", "#222222", "#6E6E6E"
plt.rcParams.update({"font.size": 11})"""),
md("""## The catchments

`attributes.csv` lists the 233 catchments the model can be applied to. `train_basin` tells whether the
catchment was used in training (its 2009-2020 test period was still never seen)."""),
code("""attrs = pd.read_csv(DATA / "attributes.csv", index_col="gauge_id")
attrs[["name", "river", "area", "elev_mean", "frac_snow", "glac_perc", "train_basin"]].head(10)"""),
code("""GAUGE = 2263    # Chamuerabach at La Punt-Chamues-ch; try others, e.g. 2355, 2034, 2009
df, stat = rm.load_catchment(DATA, GAUGE)
print(attrs.loc[GAUGE, "river"], "at", attrs.loc[GAUGE, "name"], "-", attrs.loc[GAUGE, "area"], "km2")
stat.round(2)"""),
md("## Load the trained weights"),
code("""models = rm.load_models(ROOT / "weights")
m = models[0]
n_weights = sum(p.numel() for p in m.parameters())
print(len(models), "models,", m.cfg["hidden"], "units,", n_weights, "weights each")"""),
md("""## Simulate the test period

`predict_blocks` runs the model over blocks of 365 days, each preceded by 365 days of spin-up, as in
training. It gives nearly the same result as the sequence-to-one prediction with sequences of 365 days
(used below for the cell states), but is much faster."""),
code("""test = ("2009-10-01", "2020-09-30")
sim = rm.predict_blocks(models, df, stat, *test)
te = (df.index >= test[0]) & (df.index <= test[1])
q_obs = df["Q"][te]
q_ens = sim[te].mean(axis=1)
for c in sim.columns:
    print(c, "NSE", round(rm.nse(sim[c][te], q_obs), 3))
print("Ensemble mean NSE", round(rm.nse(q_ens, q_obs), 3))"""),
code("""period = slice("2013-10-01", "2015-09-30")
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
ax[0].plot(q_obs[period], color=INK, lw=1.2, label="Observed")
ax[0].plot(q_ens[period], color=BLUE, lw=1.2, label="Regional LSTM (ensemble mean)")
ax[0].set_ylabel("Q (mm/d)")
ax[0].legend(frameon=False)
ax[1].fill_between(df.index[te], df["SWE"][te], color=GREEN, alpha=0.5, lw=0)
ax[1].set_xlim(pd.Timestamp(period.start), pd.Timestamp(period.stop))
ax[1].set_ylabel("SWE (mm)")
plt.tight_layout()"""),
md("""The ensemble mean hides how much the five models differ. The next plot shows each of them; the
figure is also saved as a PNG file next to the notebook."""),
code("""fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(q_obs[period], color=INK, lw=1.3, label="Observed", zorder=3)
for k, c in enumerate(sim.columns):
    label = f"Single models ({len(sim.columns)})" if k == 0 else None
    ax.plot(sim[c][te][period], color=BLUE, lw=0.8, alpha=0.45, label=label)
ax.plot(q_ens[period], color=RED, lw=1.3, label="Ensemble mean", zorder=4)
nse_single = [rm.nse(sim[c][te], q_obs) for c in sim.columns]
ax.set_title(f"{GAUGE} {attrs.loc[GAUGE, 'river']} at {attrs.loc[GAUGE, 'name']}, test NSE: ensemble mean "
             f"{rm.nse(q_ens, q_obs):.2f}, single models {min(nse_single):.2f} to {max(nse_single):.2f}",
             fontsize=10.5)
ax.set_ylabel("Q (mm/d)")
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(f"hydrograph_ensemble_{GAUGE}.png", dpi=150)"""),
md("""## Save the simulated discharge

The table below holds the daily discharge of the test period (mm/d): observed, each model, and the ensemble
mean. It is saved as a CSV file next to the notebook. In Colab, the file appears in the *Files* panel (folder
icon on the left), from where it can be downloaded."""),
code("""table = pd.concat([q_obs.rename("Q_obs"), sim[te].add_prefix("Q_lstm_"), q_ens.rename("Q_lstm_mean")], axis=1)
file_name = f"simulations_{GAUGE}.csv"
table.round(3).to_csv(file_name, index_label="date")
print("Saved", file_name)
table.head()"""),
md("""## Looking inside: is there a snow cell?

We run the first model with sequences of 365 days (spin-up) and keep the cell state c at the last day of
each sequence. Then we look for the cell state that is most correlated with the SWE estimated by the SLF
(not an input of the model). Following Lees et al. (2022), doi:10.5194/hess-26-3079-2022, we also fit a
linear regression from all cell states to SWE. This takes about a minute."""),
code("""d = df.loc["2008-10-01":test[1]]
sim1, c = rm.predict(models[:1], d, stat, return_states=True)
keep = np.asarray(d.index >= test[0])
c, swe = c[keep], d["SWE"].values[keep]
ok = ~np.isnan(swe)
corr = np.array([np.corrcoef(c[ok, j], swe[ok])[0, 1] for j in range(c.shape[1])])
best = int(np.nanargmax(np.abs(corr)))
print("Cell", best, "r =", round(corr[best], 3))"""),
code("""sign = np.sign(corr[best])     # the sign of a cell state is arbitrary: sign flipped if r < 0
dates = d.index[keep]
fig, ax1 = plt.subplots(figsize=(10, 3.8))
ax1.fill_between(dates, swe, color=GREEN, alpha=0.4, lw=0, label="SWE (SLF)")
ax1.set_ylabel("SWE (mm)")
ax2 = ax1.twinx()
label = f"Cell state {best}" + (", sign flipped" if sign < 0 else "") + f" (r = {abs(corr[best]):.2f})"
ax2.plot(dates, sign * c[:, best], color=RED, lw=1, label=label)
ax2.set_ylabel("Cell state (-)")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
plt.tight_layout()"""),
code("""cut = np.asarray(dates < "2015-10-01")          # fit 2009-2015, evaluate 2015-2020
A = np.c_[c, np.ones(len(c))]
w, *_ = np.linalg.lstsq(A[ok & cut], swe[ok & cut], rcond=None)
pred = A[ok & ~cut] @ w
r2 = 1 - np.sum((pred - swe[ok & ~cut]) ** 2) / np.sum((swe[ok & ~cut] - swe[ok & ~cut].mean()) ** 2)
print("Linear regression from all cell states to SWE, R2 (2015-2020):", round(r2, 2))"""),
md("""## Things to try

- Compare a snow-dominated (2263, 2355), a rain-dominated and a glacier catchment (high `glac_perc`).
  Is there still a snow cell? Is it the same cell in all catchments?
- Find a catchment with `train_basin == False`: how good is the model where it never saw discharge?
- The model knows nothing about mass balance: compare the sum of simulated and observed discharge
  over the test period."""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
with open("apply_regional_lstm.ipynb", "w", encoding="utf-8", newline="\n") as f:
    nbf.write(nb, f)
print("written")
