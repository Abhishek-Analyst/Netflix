"""Model 3 -- matrix factorization (PyTorch):  r_hat = mu + b_u + b_i + p_u . q_i

Trained with MSE + explicit L2 on embeddings and biases.
Early stopping: 2% of train is carved out as validation; the checkpoint with the
lowest validation RMSE is kept (the model overfits after ~2 epochs otherwise).
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from .. import config as C


class MF(nn.Module):
    def __init__(self, n_users, n_items, k, mu):
        super().__init__()
        self.mu = mu
        self.P = nn.Embedding(n_users, k)
        self.Q = nn.Embedding(n_items, k)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, std=0.05)
        nn.init.normal_(self.Q.weight, std=0.05)
        nn.init.zeros_(self.bu.weight)
        nn.init.zeros_(self.bi.weight)

    def forward(self, u, i):
        return (self.mu + self.bu(u).squeeze(1) + self.bi(i).squeeze(1)
                + (self.P(u) * self.Q(i)).sum(1))


def train_mf(train, n_users, n_items, device=None, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(C.SEED)
    mu = float(train.rating.mean())

    U = torch.tensor(train.u.values, dtype=torch.long, device=device)
    I = torch.tensor(train.i.values, dtype=torch.long, device=device)
    R = torch.tensor(train.rating.values, dtype=torch.float32, device=device)

    g = torch.Generator(device=device).manual_seed(C.SEED)
    val_mask = torch.rand(len(U), generator=g, device=device) < C.MF_VAL_FRACTION
    Uv, Iv, Rv = U[val_mask], I[val_mask], R[val_mask]
    Ut, It, Rt = U[~val_mask], I[~val_mask], R[~val_mask]

    model = MF(n_users, n_items, C.MF_FACTORS, mu).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C.MF_LR)

    @torch.no_grad()
    def rmse(Ue, Ie, Re):
        model.eval()
        preds = []
        for s in range(0, len(Ue), 200_000):
            preds.append(model(Ue[s:s + 200_000], Ie[s:s + 200_000]).clamp(1, 5))
        return float(torch.sqrt(((torch.cat(preds) - Re) ** 2).mean()))

    best_val, best_state, bad = float("inf"), None, 0
    n = len(Ut)
    for ep in range(C.MF_MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, C.BATCH_SIZE):
            b = perm[s:s + C.BATCH_SIZE]
            u, i, r = Ut[b], It[b], Rt[b]
            opt.zero_grad()
            pred = model(u, i)
            reg = ((model.P(u) ** 2).sum(1).mean() + (model.Q(i) ** 2).sum(1).mean()
                   + (model.bu(u) ** 2).mean() + (model.bi(i) ** 2).mean())
            loss = ((pred - r) ** 2).mean() + C.MF_L2 * reg
            loss.backward()
            opt.step()
        vr = rmse(Uv, Iv, Rv)
        improved = vr < best_val - 1e-4
        if improved:
            best_val, best_state, bad = vr, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose:
            print(f"epoch {ep + 1:2d} | val RMSE {vr:.4f}{'  <-- best' if improved else ''}")
        if bad >= C.MF_PATIENCE:
            if verbose:
                print("early stop")
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, device


@torch.no_grad()
def predict(model, device, u, i):
    Ue = torch.tensor(u, dtype=torch.long, device=device)
    Ie = torch.tensor(i, dtype=torch.long, device=device)
    preds = []
    for s in range(0, len(Ue), 200_000):
        preds.append(model(Ue[s:s + 200_000], Ie[s:s + 200_000]).clamp(1, 5))
    return torch.cat(preds).cpu().numpy()
