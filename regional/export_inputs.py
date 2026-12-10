"""Export compact model inputs for every catchment the regional LSTM can be applied to.

Writes <out>/CAMELS_CH_<gauge>.csv.gz (daily P, Tmin, Tmean, Tmax, PET, Q, SWE; 1981-2020) and
<out>/attributes.csv (static attributes as used by the model, plus name, river, coordinates,
and whether the catchment was used in training).

The Dischmabach (2327) is exported as well, although it was left out of training: the CAMELS-CH readme
states that its discharge since 1999 shows irregularities and should be used with caution
(https://zenodo.org/communities/dischma/).

Source: CAMELS-CH v0.9, Höge et al. (2023), doi:10.5194/essd-15-5755-2023, data
doi:10.5281/zenodo.15025258, licence CC BY 4.0. Gaps of up to 5 days in the inputs are interpolated.

Usage: python export_inputs.py <camels_ch_dir> ../data
Prepared with the assistance of Claude (Anthropic).
"""
import sys
from pathlib import Path
import pandas as pd
import regional_data as rd

camels_dir, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
basins = pd.read_csv(HERE / "basins.csv", index_col="gauge_id")
attrs = pd.read_csv(HERE / "static_attributes_raw.csv", index_col=0)
topo = rd.read_attribute_file(camels_dir, "topographic")

# Catchments not in basins.csv (not used in training) but exported for use in the notebooks.
EXTRA = [2327]
for g in EXTRA:
    df = rd.read_timeseries(camels_dir, g).reindex(pd.date_range("1981-01-01", "2020-12-31", freq="D"))
    clim = pd.DataFrame({g: rd.climate_indices(df)}).T
    attrs.loc[g] = rd.static_attributes(camels_dir, [g], clim).round(5).loc[g]
    basins.loc[g, ["country", "name", "river", "area", "train_basin"]] = [
        topo.country[g], topo.gauge_name[g], topo.water_body_name[g], topo.area[g], False]
basins = basins.sort_index()
attrs = attrs.loc[basins.index]

for g in basins.index:
    df = rd.read_timeseries(camels_dir, g).loc["1981-01-01":"2020-12-31"]
    df.round(2).to_csv(out / f"CAMELS_CH_{g}.csv.gz", index_label="date")

info = basins[["name", "river", "country", "area", "train_basin"]].copy()
info["name"] = info["name"].str.replace("_", " ")
info["river"] = info["river"].str.replace("_", " ")
info["lon"] = topo.gauge_lon.loc[info.index]
info["lat"] = topo.gauge_lat.loc[info.index]
info.join(attrs).to_csv(out / "attributes.csv")
print(len(info), "catchments exported to", out)
