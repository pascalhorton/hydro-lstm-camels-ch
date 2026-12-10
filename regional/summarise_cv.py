"""Summarise the 4-fold cross-validation by catchment (prediction in ungauged catchments).

Each fold model was trained without the catchments of its fold. Their test-period NSE (2009-2020) is
compared with the NSE of a model that was trained with all catchments (same setup).

Usage: python summarise_cv.py <runs_dir> <reference_run> <folds_dir> <out_csv>
Prepared with the assistance of Claude (Anthropic).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

runs, ref, folds, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
rows = []
for k in range(4):
    held = [int(x) for x in open(folds / f"fold{k}.txt").read().split()]
    r = pd.read_csv(runs / f"pub_fold{k}" / "nse_per_basin.csv", index_col="gauge_id")
    for g in held:
        rows.append(dict(gauge_id=g, fold=k, nse_ungauged=r.nse_test[g]))
cv = pd.DataFrame(rows).set_index("gauge_id")
cv["nse_gauged"] = pd.read_csv(ref / "nse_per_basin.csv", index_col="gauge_id").nse_test.reindex(cv.index)
cv.round(4).to_csv(out)
print(f"{len(cv)} catchments")
print(f"Median test NSE, catchment used in training: {cv.nse_gauged.median():.3f}")
print(f"Median test NSE, catchment left out (ungauged): {cv.nse_ungauged.median():.3f}")
print(f"Share NSE > 0.7: gauged {(cv.nse_gauged > 0.7).mean():.2f}, ungauged {(cv.nse_ungauged > 0.7).mean():.2f}")
print(f"Share NSE < 0: gauged {(cv.nse_gauged < 0).mean():.2f}, ungauged {(cv.nse_ungauged < 0).mean():.2f}")
