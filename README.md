# LSTMs for rainfall-runoff modelling on CAMELS-CH

Teaching material for the lecture "Machine learning in hydrological modelling, LSTMs" of the hydrological
modelling class at the University of Bern (HS2026).

## Contents

| Folder | Content |
|---|---|
| `data/` | Daily inputs (P, Tmin, Tmean, Tmax, PET), discharge and SWE of 232 CAMELS-CH catchments (1981-2020), and their attributes (`attributes.csv`) |
| `regional/` | A pre-trained regional LSTM (215 Swiss and neighbouring catchments, with static attributes) that can be applied to any of 232 CAMELS-CH catchments without training. See [`regional/README.md`](regional/README.md). |

A hands-on notebook in which students train an LSTM on a single catchment will be added.

## Running the notebooks

In Google Colab (no setup needed, CPU runtime):

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main/regional/apply_regional_lstm.ipynb)
`regional/apply_regional_lstm.ipynb`

Locally, in a virtual environment:

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Data

The catchment files in `data/` are derived from CAMELS-CH v0.9 (doi:10.5281/zenodo.15025258), licensed
under CC BY 4.0:

Höge, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes for 331
catchments in hydrologic Switzerland. Earth System Science Data, 15, 5755-5784,
doi:10.5194/essd-15-5755-2023.

## Licence

Code and notebooks: MIT (see `LICENSE`). Data: CC BY 4.0, as the original CAMELS-CH data.

The material was prepared with the assistance of Claude (Anthropic).
