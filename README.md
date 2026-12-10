# LSTMs for rainfall-runoff modelling on CAMELS-CH

Notebooks to train, evaluate and look inside LSTMs that simulate daily discharge in Swiss catchments,
using the CAMELS-CH dataset. Everything runs on a CPU, in Google Colab or locally. The material
accompanies the lecture on machine learning in hydrological modelling at the University of Bern.

## Contents

| File or folder | Content |
|---|---|
| `train_local_lstm.ipynb` | Tutorial: train an LSTM on one Swiss catchment, evaluate it, and find the cell state that follows the snowpack. Ends with experiments to try (sequence length, inputs, random seeds, other catchments, model size). |
| `train_local_lstm_solutions.ipynb` | The same notebook with all experiments run and discussed |
| `lstm_tools.py` | Helper functions for the tutorial (data loading, plots) |
| `data/` | Daily inputs (P, Tmin, Tmean, Tmax, PET), discharge and SWE of 233 CAMELS-CH catchments (1981-2020), and their attributes (`attributes.csv`) |
| `regional/` | A pre-trained regional LSTM (215 Swiss and neighbouring catchments, with static attributes) that can be applied to any of 233 CAMELS-CH catchments without training. See [`regional/README.md`](regional/README.md). |

## Running the notebooks

In Google Colab (no setup needed, CPU runtime):

| Notebook | |
|---|---|
| `train_local_lstm.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main/train_local_lstm.ipynb) |
| `train_local_lstm_solutions.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main/train_local_lstm_solutions.ipynb) |
| `regional/apply_regional_lstm.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main/regional/apply_regional_lstm.ipynb) |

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
