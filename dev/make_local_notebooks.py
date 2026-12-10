"""Build train_local_lstm.ipynb (experiments left open) and train_local_lstm_solutions.ipynb (experiments
filled in) from one source, so that both stay identical apart from the experiment cells.

Usage (from the repository root): python dev/make_local_notebooks.py
Then execute the solutions notebook:
    jupyter nbconvert --to notebook --execute --inplace train_local_lstm_solutions.ipynb
Prepared with the assistance of Claude (Anthropic).
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
COLAB = "https://colab.research.google.com/github/pascalhorton/hydro-lstm-camels-ch/blob/main"

# Each cell: ("md", text), ("code", text), ("task", code_open, code_solved) or ("solution_md", text).
# "task" cells differ between the two notebooks; "solution_md" cells only appear in the solutions.
CELLS = []


def md(text):
    CELLS.append(("md", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


def task(open_version, solved_version):
    CELLS.append(("task", open_version.strip("\n"), solved_version.strip("\n")))


def solution_md(text):
    CELLS.append(("solution_md", text.strip("\n")))


# ----------------------------------------------------------------------------------------------------
md("""
# Training an LSTM on a Swiss catchment

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_link})

This notebook trains a long short-term memory network (LSTM) to simulate the daily discharge of one
catchment from meteorological data, evaluates it, and looks inside it. Without ever seeing snow data, the
trained network keeps track of something that closely follows the snowpack.

The setup follows Kratzert et al. (2018), who first applied LSTMs to rainfall-runoff modelling and found
a snow-like cell state. The way the cell states are probed follows Lees et al. (2022). Everything runs on
a CPU: one training run takes two to three minutes.

Steps:

1. Setup
2. The data
3. Preparing the inputs: normalisation and sequences of 365 days
4. The model
5. Training
6. Evaluation
7. Looking inside: the snow cell
8. Experiments to try: memory length, inputs, random seeds, other catchments, model size

Data: CAMELS-CH v0.9 (Höge et al., 2023), licence CC BY 4.0.
{other_version}
""")

md("""
## 1. Setup

In Google Colab, the GitHub repository (notebooks, helper functions in `lstm_tools.py`, and data) is first
copied to the Colab machine, which takes a few seconds. Locally, run the notebook from the repository folder.
""")

code("""
import os
import sys
import time
import subprocess

REPO_URL = "https://github.com/pascalhorton/hydro-lstm-camels-ch"

if "google.colab" in sys.modules:
    repo_dir = "/content/hydro-lstm-camels-ch"
    if not os.path.exists(repo_dir):     # copy the repository only once per Colab session
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo_dir], check=True)
    os.chdir(repo_dir)                   # from here on, Colab works like a local copy
    sys.path.insert(0, repo_dir)         # so that lstm_tools.py is found

DATA = "data"                            # folder with the catchment files

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lstm_tools as lt

torch.set_num_threads(2)         # the free Colab runtime has 2 CPU cores
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 2. The data

Each catchment has one file with daily values from 1981 to 2020:

- `P`: precipitation (mm/d)
- `Tmin`, `Tmean`, `Tmax`: air temperature (°C)
- `PET`: potential evapotranspiration (mm/d), simulated by PREVAH
- `Q`: observed discharge, as specific discharge (mm/d)
- `SWE`: snow water equivalent (mm) estimated by the SLF. It is **not** given to the model; it is only
  used at the end to look inside the trained network.

The data come from CAMELS-CH (Höge et al., 2023). The first catchment is the Chamuerabach at
La Punt-Chamues-ch, in the Upper Engadine.
""")

code("""
GAUGE = 2263
df, info = lt.load_catchment(DATA, GAUGE)

print(lt.catchment_title(info))
print(f"Fraction of precipitation falling as snow: {info['frac_snow']:.2f}")
print(f"Glacier cover: {info['glac_perc']:.1f} %")
df.loc["2012-10-01":].head()
""")

code("""
lt.plot_water_year(df, "2012-10-01", title=lt.catchment_title(info) + ", water year 2012-2013")
""")

md("""
In winter, precipitation falls as snow and is stored: discharge stays low although it snows regularly.
Discharge rises in May and June, when the snowpack melts, and it is driven by temperature rather than by
rain on the same day. To predict June discharge, a model must therefore remember the precipitation of
the previous winter. This is the memory the LSTM has to learn.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 3. Preparing the inputs

The record is split into three periods: the weights are fitted on the training period, the validation
period is used to choose when to stop, and the test period is only used at the end to evaluate the model.
""")

code("""
INPUTS = ["P", "Tmin", "Tmean", "Tmax", "PET"]

TRAIN = ("1981-10-01", "2005-09-30")
VALID = ("2005-10-01", "2009-09-30")
TEST = ("2009-10-01", "2020-09-30")
""")

md("""
**Normalisation.** The inputs have very different ranges (precipitation from 0 to 100 mm/d, temperature
from -30 to 20 °C). Each input, and the discharge, is rescaled to a mean of 0 and a standard deviation
of 1. The mean and the standard deviation come from the training period only: the model must not get any
information from the test period.
""")

code("""
def normalise(df, inputs, train_period):
    train = df.loc[train_period[0]:train_period[1]]
    x_mean, x_std = train[inputs].mean(), train[inputs].std()
    q_mean, q_std = train["Q"].mean(), train["Q"].std()
    x = ((df[inputs] - x_mean) / x_std).values.astype(np.float32)   # array: days x inputs
    q = ((df["Q"] - q_mean) / q_std).values.astype(np.float32)      # array: days
    return x, q, q_mean, q_std


x, q, q_mean, q_std = normalise(df, INPUTS, TRAIN)
dates = df.index
print("Shape of the input array (days, inputs):", x.shape)
print(f"Discharge in the training period: mean {q_mean:.2f} mm/d, standard deviation {q_std:.2f} mm/d")
""")

md("""
**Sequences of 365 days.** Each sample is a sequence of the inputs over the 365 days ending at day t,
and its target is the discharge of day t (sequence-to-one). The states of the LSTM start at zero at the
beginning of every sequence, so the first part of each sequence serves as spin-up. With 365 days, a whole
winter fits in one sequence. Days with missing inputs in their sequence, or (for training and validation)
without observed discharge, are skipped.
""")

code("""
SEQ_LEN = 365


def sample_days(dates, x, q, period, seq_len, need_target=True):
    # Indices of the days t of `period` that have a complete sequence of inputs t-seq_len+1 ... t
    in_period = np.where((dates >= period[0]) & (dates <= period[1]))[0]
    days = []
    for t in in_period:
        if t < seq_len - 1:
            continue                                     # not enough days before t
        if np.isnan(x[t - seq_len + 1:t + 1]).any():
            continue                                     # missing input in the sequence
        if need_target and np.isnan(q[t]):
            continue                                     # no observed discharge on day t
        days.append(t)
    return np.array(days)


def make_batch(x, q, days, seq_len):
    # Stack the sequences ending at each day of `days`: shape (samples, seq_len, inputs)
    x_batch = np.stack([x[t - seq_len + 1:t + 1] for t in days])
    return torch.from_numpy(x_batch), torch.from_numpy(q[days])


train_days = sample_days(dates, x, q, TRAIN, SEQ_LEN)
valid_days = sample_days(dates, x, q, VALID, SEQ_LEN)
test_days = sample_days(dates, x, q, TEST, SEQ_LEN, need_target=False)
print(f"Samples: {len(train_days)} training, {len(valid_days)} validation, {len(test_days)} test")

x_batch, q_batch = make_batch(x, q, train_days[:4], SEQ_LEN)
print("Shape of a batch of 4 samples:", tuple(x_batch.shape), "-> targets:", tuple(q_batch.shape))
""")

code("""
t = int(np.where(dates == "2003-06-15")[0][0])
lt.plot_sequence(dates, x, q, t, SEQ_LEN, INPUTS)
""")

md("""
The discharge of earlier days is shown in grey only for orientation: the model does not receive it. It
has to predict Q(t) from the meteorological inputs alone.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 4. The model

One LSTM layer with 32 units reads the sequence day by day and updates its cell state (c) and hidden
state (h). After the last day, a linear layer turns the hidden state into the discharge. Dropout (30 %)
randomly switches off part of the hidden state during training, which limits overfitting. The bias of
the forget gate starts at 3, so that the cell state is kept rather than forgotten at the beginning of
training (a common choice). The model also returns the cell state of the last day: it is used in step 7.
""")

code("""
class LSTMModel(nn.Module):
    def __init__(self, n_inputs, hidden_size, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)
        # PyTorch stores the biases of the gates in the order: input, forget, cell, output
        with torch.no_grad():
            self.lstm.bias_hh_l0[hidden_size:2 * hidden_size].fill_(3.0)

    def forward(self, x):
        output, (h, c) = self.lstm(x)               # h, c: states after the last day of the sequence
        q = self.head(self.dropout(h[-1]))[:, 0]    # discharge (normalised) on the last day
        return q, c[-1]


HIDDEN = 32
SEED = 2
torch.manual_seed(SEED)                             # the initial weights are random
model = LSTMModel(len(INPUTS), HIDDEN)

n_weights = sum(p.numel() for p in model.parameters())
print(model)
print(f"Number of weights: {n_weights}")
""")

md("""
For comparison, a conceptual model such as HBV has about 15 parameters, each with a physical meaning
(Seibert and Vis, 2012). This small LSTM has about 5000 weights, none of which has a meaning on its own.
They can only be fitted because the training period has 24 years of daily data.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 5. Training

- **Loss:** mean squared error between simulated and observed (normalised) discharge.
- **Optimiser:** Adam, learning rate 0.003, reduced to 30 % after 12 epochs.
- **Batches:** the training samples are shuffled and split into batches of 256. For each batch: forward
  pass, loss, backpropagation (gradients), and one update of the weights. Gradients are clipped to a
  norm of 1 to avoid occasional very large steps.
- **Epoch:** one pass over all training samples.
- **Validation:** after each epoch, the Nash-Sutcliffe efficiency (NSE) is computed on the validation
  period. The weights of the best epoch are kept.
""")

code("""
BATCH_SIZE = 256
EPOCHS = 15


def nse(q_sim, q_obs):
    # Nash-Sutcliffe efficiency: 1 is perfect, 0 is as good as the mean observed discharge
    ok = ~np.isnan(q_obs)
    return 1 - np.sum((q_sim[ok] - q_obs[ok]) ** 2) / np.sum((q_obs[ok] - q_obs[ok].mean()) ** 2)


def predict(model, x, q, days, seq_len):
    # Normalised discharge and cell states of the last day, for every day in `days`
    model.eval()                                     # dropout off
    q_out, c_out = [], []
    with torch.no_grad():                            # no gradients needed
        for k in range(0, len(days), 1024):
            x_batch, _ = make_batch(x, q, days[k:k + 1024], seq_len)
            q_sim, c = model(x_batch)
            q_out.append(q_sim.numpy())
            c_out.append(c.numpy())
    return np.concatenate(q_out), np.concatenate(c_out)


def train(model, x, q, train_days, valid_days, seq_len, epochs=EPOCHS, seed=SEED, verbose=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=12, gamma=0.3)
    rng = np.random.default_rng(seed)
    history = []
    best_nse, best_weights = -np.inf, None
    for epoch in range(1, epochs + 1):
        model.train()                                # dropout on
        shuffled = rng.permutation(train_days)
        losses = []
        for k in range(0, len(shuffled), BATCH_SIZE):
            x_batch, q_batch = make_batch(x, q, shuffled[k:k + BATCH_SIZE], seq_len)
            optimizer.zero_grad()
            q_sim, _ = model(x_batch)                     # forward pass
            loss = ((q_sim - q_batch) ** 2).mean()        # mean squared error
            loss.backward()                               # backpropagation: gradients of the loss
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()                              # update the weights
            losses.append(loss.item())
        scheduler.step()

        q_val, _ = predict(model, x, q, valid_days, seq_len)
        valid_loss = np.mean((q_val - q[valid_days]) ** 2)
        valid_nse = nse(q_val, q[valid_days])
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), valid_loss=valid_loss, valid_nse=valid_nse))
        if valid_nse > best_nse:                          # keep the weights of the best epoch
            best_nse = valid_nse
            best_weights = {name: w.clone() for name, w in model.state_dict().items()}
        if verbose:
            print(f"epoch {epoch:2d}  training loss {np.mean(losses):.3f}  "
                  f"validation loss {valid_loss:.3f}  validation NSE {valid_nse:.3f}")
    model.load_state_dict(best_weights)
    return history
""")

code("""
start = time.time()
history = train(model, x, q, train_days, valid_days, SEQ_LEN)
training_seconds = round(time.time() - start)
print(f"Training time: {training_seconds} s")
lt.plot_training(history)
""")

md("""
The training loss keeps decreasing, because the weights are fitted to these data. The validation loss
tells whether the model also improves on years it has not been trained on. When the validation loss
stops decreasing while the training loss still does, the model starts to overfit.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 6. Evaluation

The model is now run on the test period (2009-2020), which was used neither for training nor for choosing
the epoch. The simulated discharge is converted back to mm/d.
""")

code("""
q_test, c_test = predict(model, x, q, test_days, SEQ_LEN)
q_sim = q_test * q_std + q_mean                   # back to mm/d
q_obs = df["Q"].values[test_days]
test_dates = dates[test_days]

print(f"NSE in the test period: {nse(q_sim, q_obs):.3f}")
""")

code("""
lt.plot_hydrograph(test_dates, q_obs, {"LSTM": q_sim}, "2013-10-01", "2015-09-30",
                   title=lt.catchment_title(info) + ", test period")
""")

md("""
The NSE compares the squared errors with the variance of the observations: 1 is a perfect fit, 0 means
the model is no better than the mean observed discharge. Look at the timing and the size of the melt
peaks, and at the winter low flows.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 7. Looking inside: the snow cell

For every day of the test period, the model returned its 32 cell states after reading the 365 days up to
that day. The SWE estimated by the SLF was never given to the model. If one cell state follows the SWE
closely, the network has learned on its own to store something like a snowpack. This is what Kratzert
et al. (2018) found in US catchments.

The correlation of each cell state with SWE is computed over the test period, and the cell with the
largest absolute correlation is kept.
""")

code("""
def snow_cell(c, swe):
    # Correlation of each cell state with SWE; returns the best cell and its correlation
    ok = ~np.isnan(swe)
    corr = np.array([np.corrcoef(c[ok, j], swe[ok])[0, 1] for j in range(c.shape[1])])
    best = int(np.nanargmax(np.abs(corr)))
    return best, corr[best], corr


swe = df["SWE"].values[test_days]
cell, r, corr = snow_cell(c_test, swe)
print(f"Cell most correlated with SWE: {cell}, r = {r:.2f}")
print("Five highest |r|:", np.round(np.sort(np.abs(corr))[::-1][:5], 2))
""")

code("""
lt.plot_cell_vs_swe(test_dates, c_test[:, cell], swe, cell, r, title=f"{info['river']}")
""")

md("""
The sign of a cell state carries no meaning: the following weights can just as well multiply it by a
negative number. When the correlation is negative, the cell state is therefore shown sign flipped.

The snow information may also be spread over several cells. Following Lees et al. (2022), a linear
regression from all 32 cell states to SWE is fitted on 2009-2015 and evaluated on 2015-2020. A high R²
means that SWE can be read from the cell states.
""")

code("""
def snow_probe(c, swe, dates, split="2015-10-01"):
    # Linear regression from all cell states to SWE: fitted before `split`, evaluated after it
    A = np.column_stack([c, np.ones(len(c))])
    ok = ~np.isnan(swe)
    fit = ok & (dates < split)
    evaluate = ok & (dates >= split)
    coefficients, *_ = np.linalg.lstsq(A[fit], swe[fit], rcond=None)
    swe_pred = A[evaluate] @ coefficients
    return 1 - np.sum((swe_pred - swe[evaluate]) ** 2) / np.sum((swe[evaluate] - swe[evaluate].mean()) ** 2)


r2 = snow_probe(c_test, swe, test_dates)
print(f"R² of SWE predicted from all {HIDDEN} cell states (2015-2020): {r2:.2f}")
""")

md("""
The network was only asked to predict discharge. To do so, it learned to accumulate something during
cold and wet periods and to release it when it gets warm: a snowpack, found without any snow data.
""")

# ----------------------------------------------------------------------------------------------------
md("""
## 8. Experiments to try

The function below repeats steps 2 to 7 for any catchment, set of inputs, sequence length, number of
units and random seed, and returns the results. Each run takes two to three minutes. The results of the
model trained above are stored for comparison.
""")

code("""
def run_experiment(gauge=GAUGE, inputs=INPUTS, seq_len=SEQ_LEN, hidden=HIDDEN, seed=SEED, epochs=EPOCHS):
    start = time.time()
    df, info = lt.load_catchment(DATA, gauge)
    dates = df.index
    x, q, q_mean, q_std = normalise(df, inputs, TRAIN)
    train_days = sample_days(dates, x, q, TRAIN, seq_len)
    valid_days = sample_days(dates, x, q, VALID, seq_len)
    test_days = sample_days(dates, x, q, TEST, seq_len, need_target=False)

    torch.manual_seed(seed)
    model = LSTMModel(len(inputs), hidden)
    train(model, x, q, train_days, valid_days, seq_len, epochs=epochs, seed=seed, verbose=False)

    q_test, c_test = predict(model, x, q, test_days, seq_len)
    swe = df["SWE"].values[test_days]
    cell, r, _ = snow_cell(c_test, swe)
    result = dict(gauge=gauge, title=lt.catchment_title(info), dates=dates[test_days],
                  q_obs=df["Q"].values[test_days], q_sim=q_test * q_std + q_mean, swe=swe,
                  cell=cell, r=r, c_cell=c_test[:, cell], r2=snow_probe(c_test, swe, dates[test_days]),
                  seconds=round(time.time() - start))
    result["nse"] = nse(result["q_sim"], result["q_obs"])
    print(f"gauge {gauge}, inputs {inputs}, {seq_len} days, {hidden} units, seed {seed}: "
          f"test NSE {result['nse']:.3f}, snow cell {cell} (|r| = {abs(r):.2f}), R² {result['r2']:.2f}, "
          f"{result['seconds']} s")
    return result


reference = dict(gauge=GAUGE, title=lt.catchment_title(info), dates=test_dates, q_obs=q_obs, q_sim=q_sim,
                 swe=swe, cell=cell, r=r, c_cell=c_test[:, cell], r2=r2, nse=nse(q_sim, q_obs),
                 seconds=training_seconds)
lt.summary_table({"Model above": reference})
""")

md("""
Results depend on the random seed (initial weights, order of the batches, dropout), so small
differences between two runs mean little. Experiment C shows how large this spread is.

### A. Memory: how long must the sequences be?

Train the model with sequences of 30 and 90 days instead of 365. What happens to the NSE, to the melt
peaks, and to the snow cell? Why?
""")

task("""
results_memory = {"365 days": reference}
for seq_len in []:                     # put the sequence lengths to try in this list, e.g. [30, 90]
    results_memory[f"{seq_len} days"] = run_experiment(seq_len=seq_len)

lt.summary_table(results_memory)
""", """
results_memory = {"365 days": reference}
for seq_len in [30, 90]:
    results_memory[f"{seq_len} days"] = run_experiment(seq_len=seq_len)

lt.summary_table(results_memory)
""")

code("""
simulations = {label: res["q_sim"] for label, res in results_memory.items()}
lt.plot_hydrograph(test_dates, q_obs, simulations, "2014-03-01", "2014-09-30", title="Spring and summer 2014")
for label, res in results_memory.items():
    lt.plot_cell_vs_swe(res["dates"], res["c_cell"], res["swe"], res["cell"], res["r"], title=label)
""")

solution_md("""
{memory_text}
""")

md("""
### B. Without temperature

Remove the three temperature inputs and keep only precipitation and PET. Can the model still tell rain
from snow? Look at the melt peaks and at the snow cell.
""")

task("""
inputs_without_temperature = ["P", "Tmin", "Tmean", "Tmax", "PET"]   # remove the temperature inputs
result_no_t = run_experiment(inputs=inputs_without_temperature)

lt.summary_table({"All inputs": reference, "Without temperature": result_no_t})
""", """
inputs_without_temperature = ["P", "PET"]
result_no_t = run_experiment(inputs=inputs_without_temperature)

lt.summary_table({"All inputs": reference, "Without temperature": result_no_t})
""")

code("""
lt.plot_hydrograph(test_dates, q_obs, {"All inputs": q_sim, "Without temperature": result_no_t["q_sim"]},
                   "2013-10-01", "2015-09-30", title="Effect of temperature")
lt.plot_cell_vs_swe(result_no_t["dates"], result_no_t["c_cell"], result_no_t["swe"], result_no_t["cell"],
                    result_no_t["r"], title="Without temperature")
""")

solution_md("""
{temperature_text}
""")

md("""
### C. Random seeds

Train the same model with two or three other seeds. How much does the test NSE vary? Is it always the
same cell that follows SWE? This spread is the reason why several models are often trained and their
simulations averaged (an ensemble).
""")

task("""
results_seeds = {f"seed {SEED}": reference}
for seed in []:                        # put the seeds to try in this list, e.g. [1, 3, 4]
    results_seeds[f"seed {seed}"] = run_experiment(seed=seed)

lt.summary_table(results_seeds)
""", """
results_seeds = {f"seed {SEED}": reference}
for seed in [1, 3, 4]:
    results_seeds[f"seed {seed}"] = run_experiment(seed=seed)

lt.summary_table(results_seeds)
""")

code("""
if len(results_seeds) > 1:
    ensemble = np.mean([res["q_sim"] for res in results_seeds.values()], axis=0)
    print(f"NSE of the mean of the {len(results_seeds)} models: {nse(ensemble, q_obs):.3f}")
""")

solution_md("""
{seeds_text}
""")

md("""
### D. Other catchments

Train the model on other catchments, for example:

- 2034, Broye at Payerne: Plateau, little snow (fraction of snow 0.04)
- 2268, Rhone at Gletsch: below the Rhone Glacier, 47 % glacier cover
- 2355, Landwasser at Davos: another snow-dominated catchment

Does the model work as well? Is there still a snow cell, and what does it look like where there is
little snow? All 233 catchments in `data/attributes.csv` can be used (the next cell lists some of them).
One exception to keep in mind: for 2327, Dischmabach at Davos, the CAMELS-CH readme states that discharge
since 1999 shows irregularities and should be used with caution.

Note on the SWE data: where snow survives the summer (on glaciers and at high elevation), the SWE series
drops to zero on 2 September of every year. This reset is in the data, not in the model.
""")

code("""
attributes = pd.read_csv(f"{DATA}/attributes.csv", index_col="gauge_id")
attributes[["river", "name", "area", "elev_mean", "frac_snow", "glac_perc"]].sort_values("elev_mean").iloc[::20]
""")

task("""
results_catchments = {}
for gauge in []:                       # put the gauge ids to try in this list, e.g. [2034, 2268, 2355]
    results_catchments[gauge] = run_experiment(gauge=gauge)

for gauge, res in results_catchments.items():
    lt.plot_hydrograph(res["dates"], res["q_obs"], {"LSTM": res["q_sim"]}, "2013-10-01", "2015-09-30",
                       title=res["title"])
    lt.plot_cell_vs_swe(res["dates"], res["c_cell"], res["swe"], res["cell"], res["r"], title=str(gauge))
lt.summary_table(results_catchments)
""", """
results_catchments = {}
for gauge in [2034, 2268, 2355]:
    results_catchments[gauge] = run_experiment(gauge=gauge)

for gauge, res in results_catchments.items():
    lt.plot_hydrograph(res["dates"], res["q_obs"], {"LSTM": res["q_sim"]}, "2013-10-01", "2015-09-30",
                       title=res["title"])
    lt.plot_cell_vs_swe(res["dates"], res["c_cell"], res["swe"], res["cell"], res["r"], title=str(gauge))
lt.summary_table(results_catchments)
""")

solution_md("""
{catchments_text}
""")

md("""
### E. Number of units

Train models with 8 and 64 units instead of 32. How do the number of weights, the training time and the
test NSE change? Compare the training and validation losses: does a larger model overfit?
""")

task("""
results_units = {"32 units": reference}
for hidden in []:                      # put the numbers of units to try in this list, e.g. [8, 64]
    results_units[f"{hidden} units"] = run_experiment(hidden=hidden)

lt.summary_table(results_units)
""", """
results_units = {"32 units": reference}
for hidden in [8, 64]:
    results_units[f"{hidden} units"] = run_experiment(hidden=hidden)

lt.summary_table(results_units)
""")

solution_md("""
{units_text}
""")

# ----------------------------------------------------------------------------------------------------
md("""
## Summary

- The LSTM learned to simulate discharge from meteorological data alone, and it learned a snow storage
  without being told what snow is: one cell state follows the SWE estimated by the SLF.
- This memory needs long enough sequences: the winter must fit in the sequence.
- Limits: the LSTM does not conserve mass (nothing forces the simulated discharge to be consistent with
  precipitation and evapotranspiration), it needs long records to fit its thousands of weights, and it
  can only reproduce behaviour present in its training data.
- Training one network on many catchments at once, with catchment attributes as additional inputs,
  makes better use of the data and allows applying the model to other catchments (Kratzert et al.,
  2019). A pre-trained model of this kind for CAMELS-CH is in the `regional/` folder of the repository.

## References

- Höge, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes for 331
  catchments in hydrologic Switzerland. Earth System Science Data, 15, 5755-5784,
  doi:10.5194/essd-15-5755-2023. Data: CAMELS-CH v0.9, doi:10.5281/zenodo.15025258, CC BY 4.0.
- Kratzert, F., Klotz, D., Brenner, C., Schulz, K., and Herrnegger, M. (2018). Rainfall-runoff modelling
  using Long Short-Term Memory (LSTM) networks. Hydrology and Earth System Sciences, 22, 6005-6022,
  doi:10.5194/hess-22-6005-2018.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., and Nearing, G. (2019). Towards
  learning universal, regional, and local hydrological behaviors via machine learning applied to
  large-sample datasets. Hydrology and Earth System Sciences, 23, 5089-5110, doi:10.5194/hess-23-5089-2019.
- Lees, T., et al. (2022). Hydrological concept formation inside long short-term memory (LSTM) networks.
  Hydrology and Earth System Sciences, 26, 3079-3101, doi:10.5194/hess-26-3079-2022.
- Seibert, J., and Vis, M. J. P. (2012). Teaching hydrological modeling with a user-friendly
  catchment-runoff-model software package. Hydrology and Earth System Sciences, 16, 3315-3325,
  doi:10.5194/hess-16-3315-2012.

The material was prepared with the assistance of Claude (Anthropic).
""")


# ----------------------------------------------------------------------------------------------------
SOLUTION_TEXTS = {
    "memory_text": "Results to be described.",
    "temperature_text": "Results to be described.",
    "seeds_text": "Results to be described.",
    "catchments_text": "Results to be described.",
    "units_text": "Results to be described.",
}
text_file = Path(__file__).with_name("solution_texts.py")
if text_file.exists():
    exec(text_file.read_text(encoding="utf-8"))     # defines SOLUTION_TEXTS from the executed results


def build(solved):
    name = "train_local_lstm_solutions.ipynb" if solved else "train_local_lstm.ipynb"
    other = ("A version without the experiments filled in: `train_local_lstm.ipynb`." if solved else
             "A version with all experiments run and discussed: `train_local_lstm_solutions.ipynb`.")
    nb = nbf.v4.new_notebook()
    for cell in CELLS:
        kind = cell[0]
        if kind == "md":
            text = cell[1].replace("{colab_link}", f"{COLAB}/{name}").replace("{other_version}", other)
            nb.cells.append(nbf.v4.new_markdown_cell(text))
        elif kind == "code":
            nb.cells.append(nbf.v4.new_code_cell(cell[1]))
        elif kind == "task":
            nb.cells.append(nbf.v4.new_code_cell(cell[2] if solved else cell[1]))
        elif kind == "solution_md" and solved:
            text = cell[1]
            for key, value in SOLUTION_TEXTS.items():
                text = text.replace("{" + key + "}", value.strip())
            nb.cells.append(nbf.v4.new_markdown_cell(text))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for i, cell in enumerate(nb.cells):
        cell.id = f"cell-{i:02d}"                      # stable ids: rebuilding does not change the file
    with open(ROOT / name, "w", encoding="utf-8", newline="\n") as f:
        nbf.write(nb, f)
    print("written", name)


build(solved=False)
build(solved=True)
