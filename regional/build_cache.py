"""Read all CAMELS-CH river catchments once and store them in one .npz file for fast training.

Usage: python build_cache.py <camels_ch_dir> <output.npz>
Writes, next to this script, basins.csv (gauge list, flags) and static_attributes_raw.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import regional_data as rd

camels_dir, out = sys.argv[1], sys.argv[2]
HERE = Path(__file__).resolve().parent

topo = rd.read_attribute_file(camels_dir, "topographic")
gauges = [g for g in topo.index[topo.water_body_type == "stream"]]
# Excluded: bidirectional channels (2446, 2447), as recommended in the CAMELS-CH readme, and Dischmabach
# (2327), whose discharge since 1999 shows irregularities according to the readme. export_inputs.py
# still exports 2327 so that the model can be applied to it.
gauges = [g for g in gauges if g not in (2446, 2447, 2327)]

dates = pd.date_range("1981-01-01", "2020-12-31", freq="D")
X, Q, SWE, clim, info = [], [], [], {}, []
for g in gauges:
    df = rd.read_timeseries(camels_dir, g).reindex(dates)
    if df["Q"].notna().sum() == 0:
        continue
    # Observed temperature is missing for 55 catchments outside Switzerland (and precipitation for
    # 1981-1991 in some of them): the model cannot be run there with these inputs.
    if df[rd.DYN_NAMES].isna().mean().max() > 0.05:
        continue
    X.append(df[rd.DYN_NAMES].values.astype(np.float32))
    Q.append(df["Q"].values.astype(np.float32))
    SWE.append(df["SWE"].values.astype(np.float32))
    clim[g] = rd.climate_indices(df)
    q_tr = df.loc[rd.TRAIN[0]:rd.TRAIN[1], "Q"]
    ratio = df["Q"].mean() / df.loc[df["Q"].notna(), "P"].mean()
    info.append(dict(gauge_id=g, country=topo.country[g], name=topo.gauge_name[g],
                     river=topo.water_body_name[g], area=topo.area[g],
                     n_train=int(q_tr.notna().sum()),
                     n_valid=int(df.loc[rd.VALID[0]:rd.VALID[1], "Q"].notna().sum()),
                     n_test=int(df.loc[rd.TEST[0]:rd.TEST[1], "Q"].notna().sum()),
                     runoff_ratio=round(float(ratio), 3)))
    print(g, end=" ", flush=True)

info = pd.DataFrame(info).set_index("gauge_id")
# A basin is used for training if it has at least 2 years of discharge in the training period and
# a plausible water balance (runoff ratio <= 2; excludes karst springs such as 5006 and 5002).
info["train_basin"] = (info.n_train >= 730) & (info.runoff_ratio <= 2)
clim = pd.DataFrame(clim).T
S = rd.static_attributes(camels_dir, list(info.index), clim)
print("\nNaN in statics:", S.isna().sum()[S.isna().sum() > 0].to_dict())
info.to_csv(HERE / "basins.csv")
S.round(5).to_csv(HERE / "static_attributes_raw.csv", index_label="gauge_id")
np.savez_compressed(out, X=np.stack(X), Q=np.stack(Q), SWE=np.stack(SWE), S=S.values.astype(np.float32),
                    gauges=np.array(info.index), dates=dates.values.astype("datetime64[D]"))
print(info.train_basin.sum(), "training basins of", len(info))
