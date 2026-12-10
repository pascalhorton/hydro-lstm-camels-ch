"""Data loading for the regional (multi-catchment) LSTM trained on CAMELS-CH.

The same functions are used for training (train_regional.py) and for applying the trained
model to one catchment (apply_regional.py), so that inputs are built in exactly the same way.

Data: Höge et al. (2023), CAMELS-CH, ESSD 15, 5755-5784, doi:10.5194/essd-15-5755-2023.
Prepared with the assistance of Claude (Anthropic).
"""
from pathlib import Path
import numpy as np
import pandas as pd

# Dynamic inputs (daily). Relative sunshine duration, used in the single-catchment notebook,
# is left out here: it is missing for the 55 catchments outside Switzerland.
OBS_INPUTS = ["precipitation(mm/d)", "temperature_min(degC)", "temperature_mean(degC)",
              "temperature_max(degC)"]
SIM_INPUTS = ["pet_sim(mm/d)"]
DYN_NAMES = ["P", "Tmin", "Tmean", "Tmax", "PET"]
TARGET = "discharge_spec(mm/d)"

# Static attributes. None of them uses discharge, so the model can be applied to ungauged catchments.
# Climate indices are computed from the forcing (see climate_indices), the others are read from
# the CAMELS-CH attribute files (some are transformed, see static_attributes).
CLIMATE_NAMES = ["p_mean", "pet_mean", "t_mean", "aridity", "frac_snow", "p_summer_frac",
                 "high_prec_freq", "high_prec_dur", "low_prec_freq", "low_prec_dur"]
FILE_ATTRS = {
    "topographic": ["area", "elev_mean", "elev_percentile10", "elev_percentile90", "slope_mean",
                    "steep_area_perc", "flat_area_perc"],
    "glacier": ["glac_area"],
    "landcover": ["crop_perc", "grass_perc", "scrub_perc", "dwood_perc", "mixed_wood_perc", "ewood_perc",
                  "wetlands_perc", "inwater_perc", "loose_rock_perc", "rock_perc", "urban_perc"],
    "soil": ["sand_perc", "clay_perc", "organic_perc", "tot_avail_water", "root_depth", "coarse_fragm_perc",
             "porosity", "conductivity"],
    "geology": ["geo_porosity", "geo_log10_permeability", "unconsol_sediments", "carbonate_sedimentary",
                "metamorphics"],
    "humaninfluence": ["reservoir_cap", "hp_qturb"],
}
STATIC_NAMES = CLIMATE_NAMES + ["log_area", "elev_mean", "elev_range", "slope_mean", "steep_area_perc",
                                "flat_area_perc", "glac_perc", "crop_perc", "grass_perc", "forest_perc",
                                "scrub_perc", "wetlands_perc", "inwater_perc", "rock_perc", "urban_perc",
                                "sand_perc", "clay_perc", "organic_perc", "tot_avail_water", "root_depth",
                                "coarse_fragm_perc", "porosity", "log_conductivity", "geo_porosity",
                                "geo_log10_permeability", "unconsol_sediments", "carbonate_sedimentary",
                                "metamorphics", "log_reservoir_mm", "hp_qturb_spec"]

TRAIN = ("1981-10-01", "2005-09-30")
VALID = ("2005-10-01", "2009-09-30")
TEST = ("2009-10-01", "2020-09-30")


def read_attribute_file(camels_dir, name):
    f = Path(camels_dir) / "static_attributes" / f"CAMELS_CH_{name}_attributes.csv"
    return pd.read_csv(f, skiprows=1, encoding="latin-1", index_col="gauge_id")


def read_timeseries(camels_dir, gauge):
    """Return a daily DataFrame with the five inputs (DYN_NAMES), Q (mm/d) and SWE (mm)."""
    base = Path(camels_dir) / "timeseries"
    obs = pd.read_csv(base / "observation_based" / f"CAMELS_CH_obs_based_{gauge}.csv",
                      parse_dates=["date"], index_col="date")
    sim = pd.read_csv(base / "simulation_based" / f"CAMELS_CH_sim_based_{gauge}.csv",
                      parse_dates=["date"], index_col="date")
    df = pd.DataFrame(index=obs.index)
    for name, col in zip(DYN_NAMES, OBS_INPUTS + SIM_INPUTS):
        src = obs if col in obs.columns else sim
        df[name] = src[col].interpolate(limit=5, limit_area="inside")  # fill short gaps only
    df["Q"] = obs[TARGET]
    df["SWE"] = obs["swe(mm)"]
    return df


def climate_indices(df, start="1981-10-01", end="2020-09-30"):
    """Climate indices from daily P, T and PET, following the CAMELS definitions where possible
    (Addor et al. 2017, doi:10.5194/hess-21-5293-2017). p_summer_frac (share of P falling in
    April-September) replaces the p_seasonality index of CAMELS for simplicity."""
    d = df.loc[start:end]
    p, t, pet = d["P"], d["Tmean"], d["PET"]
    p_mean = p.mean()
    out = {
        "p_mean": p_mean,
        "pet_mean": pet.mean(),
        "t_mean": t.mean(),
        "aridity": pet.mean() / p_mean,
        "frac_snow": p[t < 0].sum() / p.sum(),
        "p_summer_frac": p[p.index.month.isin([4, 5, 6, 7, 8, 9])].sum() / p.sum(),
        "high_prec_freq": (p >= 5 * p_mean).mean() * 365.25,
    }
    out["high_prec_dur"] = _mean_run_length(p >= 5 * p_mean)
    out["low_prec_freq"] = (p < 1).mean() * 365.25
    out["low_prec_dur"] = _mean_run_length(p < 1)
    return out


def _mean_run_length(flag):
    flag = flag.values.astype(int)
    runs, n = [], 0
    for v in flag:
        if v:
            n += 1
        elif n > 0:
            runs.append(n)
            n = 0
    if n > 0:
        runs.append(n)
    return float(np.mean(runs)) if runs else 0.0


def static_attributes(camels_dir, gauges, climate):
    """Static attributes (raw, not normalised) for a list of gauges. `climate` is a DataFrame of
    climate indices indexed by gauge (from climate_indices)."""
    a = pd.concat([read_attribute_file(camels_dir, k)[v] for k, v in FILE_ATTRS.items()], axis=1)
    a = a.loc[gauges]
    s = climate.loc[gauges, CLIMATE_NAMES].copy()
    s["log_area"] = np.log10(a["area"])
    s["elev_mean"] = a["elev_mean"]
    s["elev_range"] = a["elev_percentile90"] - a["elev_percentile10"]
    s["slope_mean"] = a["slope_mean"]
    s["steep_area_perc"] = a["steep_area_perc"]
    s["flat_area_perc"] = a["flat_area_perc"]
    s["glac_perc"] = 100 * a["glac_area"] / a["area"]
    for c in ["crop_perc", "grass_perc", "scrub_perc", "wetlands_perc", "inwater_perc", "urban_perc"]:
        s[c] = a[c]
    s["forest_perc"] = a["dwood_perc"] + a["mixed_wood_perc"] + a["ewood_perc"]
    s["rock_perc"] = a["rock_perc"] + a["loose_rock_perc"]
    for c in ["sand_perc", "clay_perc", "organic_perc", "tot_avail_water", "root_depth", "coarse_fragm_perc",
              "porosity", "geo_porosity", "geo_log10_permeability", "unconsol_sediments",
              "carbonate_sedimentary", "metamorphics"]:
        s[c] = a[c]
    s["log_conductivity"] = np.log10(a["conductivity"].clip(lower=1e-3))
    # Reservoir capacity (1000 m3) per catchment area (km2) gives mm of storage.
    s["log_reservoir_mm"] = np.log10(1 + a["reservoir_cap"] / a["area"])
    # Turbine capacity (m3/s) as specific discharge (mm/d).
    s["hp_qturb_spec"] = a["hp_qturb"] * 86400 / (a["area"] * 1e3)
    return s[STATIC_NAMES]
