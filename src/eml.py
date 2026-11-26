"""Trainable EML trees (Odrzywolek 2026): every node computes eml(a, b) = exp(a) - ln(b).

Each node input is a softmax-weighted mixture of the terminals {1, x_1..x_d} and, for internal nodes,
the output of the corresponding child (the multivariate form of the paper's master formula, eq. 6).
Arithmetic is real-valued: arguments are clamped (a to [-A_MAX, A_MAX], b to [B_MIN, B_MAX]) instead of
using the complex128 evaluation of the original paper. After training, a hardening phase anneals the
softmax temperature and the weights are snapped to one-hot vectors, which turns the tree into an exact
closed-form EML expression S -> 1 | x_j | eml(S, S).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

A_MAX, B_MIN, B_MAX, OUT_MAX = 15.0, 1e-6, 1e6, 50.0


def eml(a, b):
    return torch.exp(torch.clamp(a, -A_MAX, A_MAX)) - torch.log(torch.clamp(b, B_MIN, B_MAX))


class EMLTree(nn.Module):
    """Full binary EML tree in heap layout (node i has children 2i+1 and 2i+2)."""

    def __init__(self, n_features, depth=3, hybrid=False, init_std=0.1):
        super().__init__()
        self.d, self.depth, self.hybrid = n_features, depth, hybrid
        self.n_nodes = 2 ** depth - 1
        self.n_internal = 2 ** (depth - 1) - 1
        # logits[node, side, slot]; side 0 = a (exp argument), 1 = b (log argument);
        # slot 0 = constant 1, slots 1..d = features, slot d+1 = child output
        self.logits = nn.Parameter(init_std * torch.randn(self.n_nodes, 2, n_features + 2))
        mask = torch.zeros(self.n_nodes, 2, n_features + 2)
        mask[self.n_internal:, :, -1] = float("-inf")          # leaves have no child
        self.register_buffer("mask", mask)
        self.register_buffer("hard", torch.zeros(0))           # non-empty => snapped one-hot weights
        self.tau = 1.0
        self.straight_through = False      # forward with one-hot weights, backward through the softmax
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        if hybrid:
            self.linear = nn.Linear(n_features, 1)
            self.blend = nn.Parameter(torch.tensor(0.0))       # sigmoid(0) = 0.5

    def weights(self):
        if self.hard.numel():
            return self.hard
        soft = F.softmax(self.logits / self.tau + self.mask, dim=-1)
        if self.straight_through:
            hard = F.one_hot(soft.argmax(-1), soft.shape[-1]).to(soft.dtype)
            return hard + soft - soft.detach()
        return soft

    def tree_output(self, x):
        W = self.weights()
        n = x.shape[0]
        Z = torch.cat([torch.ones(n, 1, dtype=x.dtype, device=x.device), x], dim=1)
        terms = Z @ W[..., :-1].reshape(-1, self.d + 1).T          # (n, n_nodes * 2)
        terms = terms.view(n, self.n_nodes, 2)
        child = None
        for level in range(self.depth - 1, -1, -1):
            lo, hi = 2 ** level - 1, 2 ** (level + 1) - 1
            a, b = terms[:, lo:hi, 0], terms[:, lo:hi, 1]
            if child is not None:
                pair = child.view(n, hi - lo, 2)
                a = a + W[lo:hi, 0, -1] * pair[..., 0]
                b = b + W[lo:hi, 1, -1] * pair[..., 1]
            child = eml(a, b)
        return torch.clamp(child[:, 0], -OUT_MAX, OUT_MAX)

    def forward(self, x):
        out = self.scale * self.tree_output(x) + self.bias
        if not self.hybrid:
            return out
        alpha = torch.sigmoid(self.blend)
        return alpha * out + (1 - alpha) * self.linear(x).squeeze(-1)

    # ---- symbolic extraction -------------------------------------------------------------
    def snap(self):
        """Replace the softmax weights with one-hot vectors at their argmax."""
        W = F.softmax(self.logits + self.mask, dim=-1).detach()
        self.hard = F.one_hot(W.argmax(-1), W.shape[-1]).to(W.dtype)

    def expression(self, names):
        """Snapped tree as a nested eml(...) string over the given feature names."""
        assert self.hard.numel(), "call snap() first"
        choice = self.hard.argmax(-1).tolist()

        def term(node, side):
            s = choice[node][side]
            if s == 0:
                return "1"
            if s == self.d + 1:
                return build(2 * node + 1 + side)
            return names[s - 1]

        def build(node):
            return f"eml({term(node, 0)}, {term(node, 1)})"

        return build(0)


def reference_tree_output(model, x):
    """Slow recursive evaluation used only by the tests to check the vectorised forward pass."""
    W = model.weights()
    ones = torch.ones(x.shape[0], dtype=x.dtype)

    def node_val(i):
        leaf = i >= model.n_internal
        args = []
        for side in (0, 1):
            v = W[i, side, 0] * ones + x @ W[i, side, 1:model.d + 1]
            if not leaf:
                v = v + W[i, side, -1] * node_val(2 * i + 1 + side)
            args.append(v)
        return eml(*args)

    return torch.clamp(node_val(0), -OUT_MAX, OUT_MAX)


def _epoch(model, loader, opt):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss = F.mse_loss(model(xb), yb)
        if torch.isfinite(loss):
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


@torch.no_grad()
def _mse(model, X, y):
    model.eval()
    v = F.mse_loss(model(X), y).item()
    return v if np.isfinite(v) else float("inf")


@torch.no_grad()
def refit_readout(model, X, y):
    """Least-squares scale/bias for a snapped pure tree (closed form, train data only)."""
    z = model.tree_output(X)
    A = torch.stack([z, torch.ones_like(z)], 1)
    sol = torch.linalg.lstsq(A, y[:, None]).solution.ravel()
    model.scale.copy_(sol[0])
    model.bias.copy_(sol[1])


def _tensors(X_tr, y_tr, X_va, y_va, seed, batch):
    Xt, yt = torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(y_tr, dtype=torch.float32)
    Xv, yv = torch.as_tensor(X_va, dtype=torch.float32), torch.as_tensor(y_va, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=batch,
                                         shuffle=True, generator=gen)
    return Xt, yt, Xv, yv, loader


def harden_and_snap(model, X_tr, y_tr, X_va, y_va, seed=0, lr=3e-3, batch=512,
                    harden_epochs=60, tau_end=0.02, st_epochs=40):
    """Post-processing in the spirit of the original paper, on a copy of the model.

    1) anneal the softmax temperature from 1 to tau_end while training continues;
    2) straight-through phase: the forward pass already uses the one-hot (argmax) weights, gradients flow
       through the softmax, and the epoch with the lowest validation MSE is kept. Without this phase,
       annealing alone can leave near-tied logits, so the trained model and its argmax snap differ;
    3) snap to one-hot weights and refit the affine read-out by least squares on the training block.
    Returns (model, info).
    """
    torch.manual_seed(seed)
    model = copy.deepcopy(model)
    Xt, yt, Xv, yv, loader = _tensors(X_tr, y_tr, X_va, y_va, seed, batch)
    t0 = time.time()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for tau in np.geomspace(1.0, tau_end, harden_epochs):
        model.tau = float(tau)
        _epoch(model, loader, opt)
    info = {"val_mse_hardened": _mse(model, Xv, yv)}
    model.tau = 1.0
    model.straight_through = True
    best, best_state = _mse(model, Xv, yv), copy.deepcopy(model.state_dict())
    for _ in range(st_epochs):
        _epoch(model, loader, opt)
        v = _mse(model, Xv, yv)
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    info["val_mse_straight_through"] = best
    model.straight_through = False
    model.snap()
    refit_readout(model, Xt, yt)
    info["val_mse_snapped"] = _mse(model, Xv, yv)
    info["harden_seconds"] = time.time() - t0
    return model, info


def train_eml(X_tr, y_tr, X_va, y_va, seed=0, depth=3, hybrid=False, lr=3e-3, batch=512,
              max_epochs=800, patience=25, log=None, make_model=None):
    """Adam training with early stopping on validation MSE. Returns (model, info).

    make_model(n_features) builds a different module trained with exactly the same loop (used for the
    control models that replace the EML branch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt, yt, Xv, yv, loader = _tensors(X_tr, y_tr, X_va, y_va, seed, batch)
    model = make_model(X_tr.shape[1]) if make_model else EMLTree(X_tr.shape[1], depth=depth, hybrid=hybrid)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5)
    t0 = time.time()
    best, best_state, wait, hist = float("inf"), copy.deepcopy(model.state_dict()), 0, []
    for ep in range(max_epochs):
        _epoch(model, loader, opt)
        v = _mse(model, Xv, yv)
        hist.append(v)
        sched.step(v)
        if v < best - 1e-6:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    info = {"epochs": len(hist), "val_mse_soft": best, "val_curve": hist,
            "train_seconds": time.time() - t0}
    if hasattr(model, "blend"):
        info["blend_alpha"] = float(torch.sigmoid(model.blend))
    if log:
        log(f"EML depth={depth} hybrid={hybrid} seed={seed} epochs={info['epochs']} val={best:.4f}")
    return model, info


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
