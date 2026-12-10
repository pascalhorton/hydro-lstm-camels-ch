"""Train a regional LSTM on all CAMELS-CH river catchments with complete forcing.

Setup following Kratzert et al. (2019), doi:10.5194/hess-23-5089-2019: one LSTM for all catchments,
static attributes appended to the daily inputs at every time step, and the NSE* loss (squared
errors weighted by 1/(std of Q in the catchment + 0.1)^2) so that every catchment counts the same.

For speed on a CPU, training uses chunks of SPIN + PRED days. Only the last PRED days enter the loss,
so every prediction has at least SPIN days of spin-up. A sequence-to-one prediction with a
sequence of 365 days (as in the notebook) corresponds to the first predicted day of a chunk.

Usage: python train_regional.py <cache.npz> <out_dir> [--hidden 128] [--seed 1] [--epochs 30] ...
Prepared with the assistance of Claude (Anthropic).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import regional_data as rd

p = argparse.ArgumentParser()
p.add_argument("cache"); p.add_argument("out")
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--spin", type=int, default=365)
p.add_argument("--pred", type=int, default=365)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--dropout", type=float, default=0.4)
p.add_argument("--chunks_per_epoch", type=int, default=6000)
p.add_argument("--threads", type=int, default=14)
p.add_argument("--max_minutes", type=float, default=1e9)
p.add_argument("--exclude", default="", help="file with gauge ids to leave out of training (cross-validation)")
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(a.threads)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent

d = np.load(a.cache)
X, Q, S, gauges = d["X"], d["Q"], d["S"], d["gauges"]
dates = pd.DatetimeIndex(d["dates"])
info = pd.read_csv(HERE / "basins.csv", index_col="gauge_id").loc[gauges]
train_mask = info.train_basin.values.copy()
if a.exclude:
    excl = set(int(x) for x in open(a.exclude).read().split())
    train_mask &= ~np.isin(gauges, list(excl))
tb = np.where(train_mask)[0]


def period(p_):
    return (dates >= p_[0]) & (dates <= p_[1])


tr_t = period(rd.TRAIN)
# Normalisation: mean and std over the training period and the training catchments.
x_mu = np.nanmean(X[tb][:, tr_t], axis=(0, 1)); x_sd = np.nanstd(X[tb][:, tr_t], axis=(0, 1))
s_mu = S[tb].mean(0); s_sd = S[tb].std(0) + 1e-6
q_mu = float(np.nanmean(Q[tb][:, tr_t])); q_sd = float(np.nanstd(Q[tb][:, tr_t]))
Xn = np.nan_to_num((X - x_mu) / x_sd).astype(np.float32)   # rare remaining gaps set to the mean
Sn = ((S - s_mu) / s_sd).astype(np.float32)
Qn = ((Q - q_mu) / q_sd).astype(np.float32)
# Per-catchment std of normalised Q (training period), for the NSE* loss weights.
q_std_b = np.nanstd(Qn[:, tr_t], axis=1)
w_b = (1.0 / (np.nan_to_num(q_std_b, nan=1.0) + 0.1) ** 2).astype(np.float32)

L = a.spin + a.pred
t_idx = np.arange(len(dates))
# Possible chunk end positions in the training period, per training catchment, with at least
# 30 observed days in the predicted block.
cands = []
for b in tb:
    ends = t_idx[tr_t & (t_idx >= L - 1)]
    obs = ~np.isnan(Qn[b])
    cs = np.concatenate([[0], np.cumsum(obs)])
    n_obs = cs[ends + 1] - cs[ends + 1 - a.pred]
    for e in ends[n_obs >= 30]:
        cands.append((b, e))
cands = np.array(cands)
print(f"{len(tb)} training catchments, {len(cands)} possible chunks", flush=True)


class RegionalLSTM(nn.Module):
    def __init__(self, n_dyn, n_stat, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn + n_stat, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        with torch.no_grad():  # forget-gate bias = 3: start by remembering
            self.lstm.bias_hh_l0[hidden:2 * hidden].fill_(3.0)

    def forward(self, x_dyn, x_stat):
        x = torch.cat([x_dyn, x_stat[:, None, :].expand(-1, x_dyn.shape[1], -1)], dim=2)
        h, _ = self.lstm(x)
        return self.head(self.drop(h))[..., 0]


def make_batch(bs, es, length):
    xb = np.stack([Xn[b, e - length + 1:e + 1] for b, e in zip(bs, es)])
    return torch.from_numpy(xb), torch.from_numpy(Sn[bs])


def predict_period(model, basins, p_, pred=365, spin=365):
    """Predict Q (mm/d) for whole periods, in blocks of `pred` days each preceded by `spin` days."""
    model.eval()
    sel = np.where(period(p_))[0]
    blocks = [sel[k:k + pred] for k in range(0, len(sel), pred)]
    out_ = np.full((len(basins), len(dates)), np.nan, np.float32)
    jobs = [(i, b, blk) for i, b in enumerate(basins) for blk in blocks]
    with torch.no_grad():
        for k in range(0, len(jobs), 256):
            part = jobs[k:k + 256]
            # group by block length so that tensors are rectangular
            for n in sorted(set(len(j[2]) for j in part)):
                pj = [j for j in part if len(j[2]) == n]
                es = np.array([j[2][-1] for j in pj]); bs = np.array([j[1] for j in pj])
                xd, xs = make_batch(bs, es, spin + n)
                y = model(xd, xs)[:, -n:].numpy() * q_sd + q_mu
                for (i, b, blk), yy in zip(pj, y):
                    out_[i, blk] = yy
    return out_


def nse(sim, obs):
    m = ~np.isnan(obs) & ~np.isnan(sim)
    if m.sum() < 100:
        return np.nan
    return 1 - np.sum((sim[m] - obs[m]) ** 2) / np.sum((obs[m] - obs[m].mean()) ** 2)


def median_nse(model, basins, p_):
    sim = predict_period(model, basins, p_)
    v = [nse(sim[i], Q[b]) for i, b in enumerate(basins)]
    return float(np.nanmedian(v)), v


model = RegionalLSTM(X.shape[2], S.shape[1], a.hidden, a.dropout)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(a.epochs * 0.5), int(a.epochs * 0.8)], gamma=0.3)
w_t = torch.from_numpy(w_b)
val_basins = tb
config = dict(vars(a), dyn_names=rd.DYN_NAMES, static_names=rd.STATIC_NAMES, x_mu=x_mu.tolist(),
              x_sd=x_sd.tolist(), s_mu=s_mu.tolist(), s_sd=s_sd.tolist(), q_mu=q_mu, q_sd=q_sd,
              train_gauges=[int(g) for g in gauges[tb]])
best, log = -1e9, []
t0 = time.time()
for ep in range(a.epochs):
    model.train()
    pick = cands[np.random.choice(len(cands), a.chunks_per_epoch, replace=False)]
    losses = []
    for k in range(0, len(pick), a.batch):
        bs, es = pick[k:k + a.batch, 0], pick[k:k + a.batch, 1]
        xd, xs = make_batch(bs, es, L)
        yt = torch.from_numpy(np.stack([Qn[b, e - a.pred + 1:e + 1] for b, e in zip(bs, es)]))
        y = model(xd, xs)[:, -a.pred:]
        m = ~torch.isnan(yt)
        err = (y - torch.nan_to_num(yt)) ** 2 * w_t[bs][:, None]
        loss = (err * m).sum() / m.sum()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    sched.step()
    v, _ = median_nse(model, val_basins, rd.VALID)
    log.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)), val_median_nse=v, minutes=(time.time() - t0) / 60))
    print(f"epoch {ep + 1:2d}  loss {np.mean(losses):.4f}  val median NSE {v:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if v > best:
        best = v
        torch.save(dict(state_dict=model.state_dict(), config=config, epoch=ep + 1), out / "model.pt")
    pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
    if (time.time() - t0) / 60 > a.max_minutes:
        print("time limit reached", flush=True)
        break

# Evaluation of the best weights on all catchments (validation and test periods)
model.load_state_dict(torch.load(out / "model.pt")["state_dict"])
all_b = np.arange(len(gauges))
_, nv = median_nse(model, all_b, rd.VALID)
sim_te = predict_period(model, all_b, rd.TEST)
nt = [nse(sim_te[i], Q[i]) for i in all_b]
res = pd.DataFrame(dict(gauge_id=gauges, trained=train_mask, nse_valid=nv, nse_test=nt)).set_index("gauge_id")
res.to_csv(out / "nse_per_basin.csv")
np.save(out / "sim_test.npy", sim_te[:, period(rd.TEST)])
tr = res[res.trained]
summary = dict(best_val_median_nse=best, test_median_nse_trained=float(tr.nse_test.median()),
               test_mean_nse_trained=float(tr.nse_test.mean()),
               test_median_nse_not_trained=float(res[~res.trained].nse_test.median()),
               n_trained=int(res.trained.sum()), minutes=(time.time() - t0) / 60)
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
