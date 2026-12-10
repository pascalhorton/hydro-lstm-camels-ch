# Pre-trained regional LSTM for CAMELS-CH

An LSTM trained on 215 catchments of CAMELS-CH at once, with static catchment attributes as additional
inputs (Kratzert et al., 2019). The weights are provided, so that the model can be applied to any of the
233 catchments listed in `../data/attributes.csv` without training.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main/regional/apply_regional_lstm.ipynb)

## Contents

| File | Content |
|---|---|
| `apply_regional_lstm.ipynb` | Example: apply the model to one catchment, evaluate it, find the snow cell |
| `weights/*.pt` | Trained weights (ensemble of 5 models, 256 units each) and normalisation statistics |
| `../data/CAMELS_CH_<id>.csv.gz` | Daily inputs, discharge and SWE of each catchment (1981-2020), shared with the other notebooks |
| `../data/attributes.csv` | Static attributes used by the model, names, coordinates, `train_basin` flag |
| `regional_model.py` | Model class, loading, prediction (used by the notebook) |
| `regional_data.py` | Reading CAMELS-CH and computing the attributes (used for training and applying) |
| `build_cache.py`, `train_regional.py` | Data preparation and training |
| `evaluate_regional.py`, `probe_snow.py`, `plot_snow_cell.py`, `summarise_cv.py`, `export_inputs.py` | Evaluation, figures and export |
| `make_notebook.py` | Generates `apply_regional_lstm.ipynb` |
| `results/` | Performance per catchment, cross-validation, snow-cell probe, figures |

## Model

- **Inputs (daily):** precipitation, Tmin, Tmean, Tmax (observation-based) and PET (PREVAH simulation).
  Relative sunshine duration, used in the single-catchment notebook, is left out: it is missing outside
  Switzerland.
- **Static attributes (40):** climate indices computed from the inputs (mean P, PET and T, aridity, fraction
  of snow, share of summer precipitation, frequency and duration of high and low precipitation), topography
  (log area, mean elevation, elevation range, slope, steep and flat areas), glacier share, land cover,
  soils, geology, reservoir storage and turbine capacity. No attribute is derived from discharge, so the
  model can also be run in ungauged catchments. They are appended to the daily inputs at every time step.
- **Network:** one LSTM layer with 256 units, dropout 0.4, linear layer from h to Q. Forget-gate bias
  initialised to 3. About 310,000 weights per model.
- **Loss:** NSE* (Kratzert et al., 2019): squared errors weighted by 1/(std of Q in the catchment + 0.1)²,
  so that every catchment counts the same.
- **Normalisation:** mean and std over the training period and the training catchments (inputs,
  attributes and discharge).
- **Training:** Adam (lr 1e-3, multiplied by 0.3 after 50% and 80% of the epochs), batch of 64 sequences, 30 epochs
  of 6000 sequences, gradient clipping at 1.0, weights of the best validation median NSE kept. For speed,
  training uses sequences of 730 days in which only the last 365 days enter the loss (each prediction has
  at least 365 days of spin-up). The model is applied either sequence-to-one with sequences of 365 days
  (as in the lecture), or in blocks of 365 days preceded by 365 days of spin-up; both give nearly the same
  discharge (mean absolute difference 0.005-0.02 mm/d in the tests).
- **Periods:** training 1981-10-01 to 2005-09-30, validation 2005-10-01 to 2009-09-30, test 2009-10-01 to
  2020-09-30 (as in the single-catchment notebook).
- **Ensemble:** 5 models trained with different random seeds; the ensemble mean is used.

### Catchments

Of the 331 CAMELS-CH catchments, the 33 lakes are left out, and so are 2446 and 2447 (bidirectional
channels, as recommended in the CAMELS-CH readme). 8 large rivers without specific discharge are left out,
and so are 55 catchments without observed temperature (24 in Germany, 19 in Austria, 9 in France, 3 in
Italy). 2327 (Dischmabach) was also left out of training, because the CAMELS-CH readme states that its
discharge since 1999 shows irregularities and should be used with caution. Its data are nevertheless in
`../data/`, so that the model can be applied to it, as to a catchment it never saw. This gives 233
catchments. 215 of them are used for training: 17 have less than 2 years of discharge in the training
period, or a runoff ratio above 2 (karst springs such as 5006), and the 233rd is the Dischmabach.

## Results (test period 2009-10-01 to 2020-09-30)

| Model | Median NSE | Median KGE | Share with NSE > 0.7 |
|---|---|---|---|
| Regional LSTM, ensemble mean of 5 models | 0.859 | 0.819 | 89% |
| Regional LSTM, single models | 0.844-0.854 | | |
| PREVAH (simulation provided with CAMELS-CH) | 0.534 | 0.605 | 24% |

211 catchments used in training and with at least one year of discharge in the test period. Per catchment:
`results/nse_test.csv`. Examples (ensemble mean): 2263 Chamuerabach 0.88 (the single-catchment LSTM of the
lecture reaches 0.89), 2355 Landwasser 0.95, 2034 Broye 0.89, 2009 Rhône at Porte du Scex 0.84. The
weakest catchments are regulated (for example 2239 Spöl below the Livigno dam, 2606 Rhône at the outlet of
Lake Geneva, 2418 Julia, 3019 Ill), sometimes without any reservoir in the attributes because the
reservoir lies outside Switzerland. Only 2 catchments have a negative NSE.

![NSE distribution](results/nse_cdf.png)

**Ungauged catchments.** In a 4-fold cross-validation by catchment (each catchment predicted by a model
trained without it; 128 units, 20 epochs, one seed), the median test NSE drops from 0.84 (same setup,
catchment used in training) to 0.65; 42% of the catchments keep an NSE above 0.7 and 15% fall below 0
(`results/cv_ungauged.csv`). Even so, the ungauged LSTM beats PREVAH in 62% of the catchments. The weights are therefore most reliable
for the catchments used in training; for other catchments, expect a clearly lower performance.

**Snow cell.** As in the single-catchment model of the lecture, some cell states follow the snow
water equivalent estimated by the SLF, although SWE is never given to the model. In the first model of the
ensemble (`regional_lstm_h256_seed1.pt`), the cell state most correlated with SWE reaches a median |r| of
0.97 over 52 snow-dominated catchments (frac_snow > 0.35), and a linear regression from all 256 cell states
to SWE gives a median R² of 0.92 (fitted 2009-2015, evaluated 2015-2020; Lees et al., 2022). The same cell
(171) has |r| > 0.9 in 92% of these catchments: the network uses one shared "snow cell" for all of them.
`results/snow_probe.csv`, `results/snow_corr_per_cell.csv`.

![Cell 171 and SWE](results/snow_cell_171.png)

## Limitations

- The LSTM does not conserve mass: nothing forces the simulated discharge to match precipitation minus
  evapotranspiration.
- Regulated catchments (reservoirs, hydropower, lake outflows) remain the weakest: the attributes only
  describe the regulation crudely.
- Climate attributes are computed over 1981-2020, which includes the test period (as is usual with CAMELS
  attributes).
- The model only knows the conditions of 1981-2005. Applying it to other periods, other climates, or
  catchments very different from those in CAMELS-CH is an extrapolation.

## How to run

```
pip install -r ../requirements.txt
jupyter notebook apply_regional_lstm.ipynb
```

To retrain (about 2 h per model with 256 units on 7 CPU threads):

```
python build_cache.py <CAMELS-CH folder> cache.npz
python train_regional.py cache.npz runs/h256_s1 --hidden 256 --seed 1
python evaluate_regional.py <CAMELS-CH folder> weights results
```

## References

- Höge, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes for 331
  catchments in hydrologic Switzerland. Earth System Science Data, 15, 5755-5784,
  doi:10.5194/essd-15-5755-2023. Data: CAMELS-CH v0.9, doi:10.5281/zenodo.15025258, licence CC BY 4.0.
- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., and Herrnegger, M. (2018). Rainfall-runoff modelling
  using Long Short-Term Memory (LSTM) networks. HESS, 22, 6005-6022, doi:10.5194/hess-22-6005-2018.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., and Nearing, G. (2019). Towards learning
  universal, regional, and local hydrological behaviors via machine learning applied to large-sample
  datasets. HESS, 23, 5089-5110, doi:10.5194/hess-23-5089-2019.
- Lees, T., Reece, S., Kratzert, F., Klotz, D., Gauch, M., De Bruijn, J., Kumar Sahu, R., Greve, P.,
  Slater, L., and Dadson, S. J. (2022). Hydrological concept formation inside long short-term memory (LSTM)
  networks. HESS, 26, 3079-3101, doi:10.5194/hess-26-3079-2022.
- Addor, N., Newman, A. J., Mizukami, N., and Clark, M. P. (2017). The CAMELS data set: catchment attributes
  and meteorology for large-sample studies. HESS, 21, 5293-5313, doi:10.5194/hess-21-5293-2017.

The material was prepared with the assistance of Claude (Anthropic).
