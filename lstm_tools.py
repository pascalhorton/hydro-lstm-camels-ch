"""Helper functions for train_local_lstm.ipynb: reading the data and plotting.

The steps that matter for understanding the LSTM (normalisation, sequences, model, training loop, NSE,
cell states) are written out in the notebook itself. This file only holds the plumbing.

Data: CAMELS-CH v0.9, Höge et al. (2023), ESSD 15, 5755-5784, doi:10.5194/essd-15-5755-2023
(doi:10.5281/zenodo.15025258, licence CC BY 4.0).
Prepared with the assistance of Claude (Anthropic).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BLUE, RED, GREEN, AMBER, INK, MUTED = "#1F77B4", "#E4003C", "#1B9E77", "#C7880A", "#222222", "#6E6E6E"
COLOURS = [BLUE, RED, GREEN, AMBER, MUTED]
UNITS = {"P": "mm/d", "Tmin": "°C", "Tmean": "°C", "Tmax": "°C", "PET": "mm/d", "Q": "mm/d", "SWE": "mm"}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 11})


def load_catchment(data_dir, gauge):
    """Read the daily data and the attributes of one catchment.

    data_dir: local folder or URL containing CAMELS_CH_<gauge>.csv.gz and attributes.csv.
    Returns a DataFrame (P, Tmin, Tmean, Tmax, PET, Q, SWE; one row per day) and a Series of attributes.
    """
    data_dir = str(data_dir).rstrip("/")
    df = pd.read_csv(f"{data_dir}/CAMELS_CH_{gauge}.csv.gz", parse_dates=["date"], index_col="date")
    attrs = pd.read_csv(f"{data_dir}/attributes.csv", index_col="gauge_id", encoding="utf-8")
    return df, attrs.loc[int(gauge)]


def catchment_title(info):
    """Short description of a catchment, e.g. 'Chamuerabach at La Punt-Chamues-ch (73 km², 2544 m)'."""
    return f"{info['river']} at {info['name']} ({info['area']:.0f} km², mean elevation {info['elev_mean']:.0f} m)"


def plot_water_year(df, start, title=""):
    """Precipitation, temperature, discharge and SWE over one water year starting at `start`."""
    end = pd.Timestamp(start) + pd.DateOffset(years=1) - pd.Timedelta(days=1)
    d = df.loc[start:end]
    fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.3, 1]))
    ax[0].bar(d.index, d["P"], width=1, color=BLUE)
    ax[0].set_ylabel("P (mm/d)")
    ax[1].fill_between(d.index, d["Tmin"], d["Tmax"], color=AMBER, alpha=0.3, lw=0, label="Tmin to Tmax")
    ax[1].plot(d.index, d["Tmean"], color=AMBER, lw=1.2, label="Tmean")
    ax[1].axhline(0, color=MUTED, lw=0.8, ls="--")
    ax[1].set_ylabel("T (°C)")
    ax[1].legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5)
    ax[2].plot(d.index, d["Q"], color=INK, lw=1.2)
    ax[2].set_ylabel("Q (mm/d)")
    ax[3].fill_between(d.index, d["SWE"], color=GREEN, alpha=0.5, lw=0)
    ax[3].set_ylabel("SWE (mm)")
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    plt.show()


def plot_sequence(dates, x, q, t, seq_len, inputs):
    """The normalised inputs of the sequence ending at day t, and the target Q(t)."""
    window = np.arange(t - seq_len + 1, t + 1)
    fig, ax = plt.subplots(len(inputs) + 1, 1, figsize=(10, 1.25 * (len(inputs) + 1) + 0.8), sharex=True)
    for j, name in enumerate(inputs):
        ax[j].plot(dates[window], x[window, j], color=COLOURS[j % len(COLOURS)], lw=1)
        ax[j].set_ylabel(name, rotation=0, ha="right", va="center")
    ax[-1].plot(dates[window], q[window], color=MUTED, lw=1, label="Q (not an input)")
    ax[-1].plot(dates[t], q[t], "o", color=RED, ms=7, label="target Q(t)")
    ax[-1].set_ylabel("Q", rotation=0, ha="right", va="center")
    ax[-1].legend(frameon=False, loc="upper center", ncol=2, fontsize=9.5)
    ax[0].set_title(f"One sample: {seq_len} days of normalised inputs (-) ending at t = {dates[t]:%Y-%m-%d}",
                    color=INK)
    fig.tight_layout()
    plt.show()


def plot_training(history):
    """Training and validation loss, and validation NSE, per epoch."""
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h["epoch"], h["train_loss"], "o-", color=BLUE, label="Training")
    ax[0].plot(h["epoch"], h["valid_loss"], "o-", color=RED, label="Validation")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss: MSE of normalised Q (-)")
    ax[0].legend(frameon=False)
    best = h["valid_nse"].idxmax()
    ax[1].plot(h["epoch"], h["valid_nse"], "o-", color=RED)
    ax[1].plot(h["epoch"][best], h["valid_nse"][best], "o", ms=12, mfc="none", color=INK,
               label=f"best: epoch {h['epoch'][best]}, NSE {h['valid_nse'][best]:.3f}")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("NSE, validation period (-)")
    ax[1].legend(frameon=False, loc="lower right")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_hydrograph(dates, q_obs, simulations, start, end, title=""):
    """Observed discharge and one or more simulations (dict: label -> values) between start and end."""
    keep = (dates >= start) & (dates <= end)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(dates[keep], q_obs[keep], color=INK, lw=1.3, label="Observed")
    for k, (label, q_sim) in enumerate(simulations.items()):
        ax.plot(dates[keep], q_sim[keep], color=COLOURS[k % len(COLOURS)], lw=1.1, label=label)
    ax.set_ylabel("Q (mm/d)")
    ax.set_title(title, color=INK)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_cell_vs_swe(dates, cell_values, swe, cell, r, title=""):
    """One cell state against SWE. If the correlation is negative, the cell state is shown sign flipped."""
    sign = 1 if r >= 0 else -1
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(dates, swe, color=GREEN, alpha=0.45, lw=0)
    ax.set_ylabel("SWE (mm)", color=GREEN)
    ax2 = ax.twinx()
    ax2.plot(dates, sign * cell_values, color=RED, lw=1.1)
    ax2.set_ylabel(f"Cell state c{cell} (-)" + (", sign flipped" if sign < 0 else ""), color=RED)
    ax.set_title(f"{title}: cell state {cell} (red) and SWE from the SLF (green), r = {abs(r):.2f}", color=INK)
    fig.tight_layout()
    plt.show()


def summary_table(results):
    """Table of experiment results (dict: label -> result of run_experiment)."""
    rows = {label: {"test NSE": r["nse"], "snow cell": r["cell"], "|r| with SWE": abs(r["r"]),
                    "R² of SWE from all cells": r["r2"], "training time (s)": r["seconds"]}
            for label, r in results.items()}
    return pd.DataFrame(rows).T.round(3)
