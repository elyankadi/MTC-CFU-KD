"""MTC-CFU: Memorization-Targeted Counterfactual CFU (N1 algorithm; specification n1/MTC_CFU_SPEC.md).

A CFU extension. It replaces CFU's label-free contrastive leaver step and its FedAvg (p_u-diluted)
unlearning aggregation with one undiluted federated unlearning round in which the leaving client u:

  1. scores each of its training examples by a confidence history it accumulated during ordinary
     federated training: s_i = 1 - mean_{t in T} p_{theta_t}(y_i | x_i), over the global models
     theta_t it received at the logging rounds T (default every 5th round, t = 5, 10, ..., T_l);
  2. estimates how many of its examples are fitted only because they were trained on:
     k_raw = (acc(M0; D_u) - acc(M0; V_u)) * n_u,  k_hat = min(max(round_half_even(k_raw), 0), |C|),
     C = {i : argmax f_M0(x_i) = y_i}  (already-misclassified examples are never forget targets);
  3. selects S = the k_hat members of C with the largest s_i (stable sort; ties -> lower index);
  4. builds counterfactual targets y~_i = the class M0 ranks highest after the true class;
  5. trains locally on its own data only:
     L_u(theta) = CE_mean(theta; S, y~) + beta * CE_mean(theta; D_u \\ S, y)
     (SGD, lr 1e-3, momentum 0.9, K = 400 steps, batches of 64 drawn with replacement from each set,
      a term is dropped when its set is empty);
the retained clients perform their ordinary local round from M0; the server aggregates undiluted
     theta_1 = FedAvg(uploads with the leaver's theta_u) + (1 - p_u) (theta_u - M0)
             = M0 + Delta_u + sum_{k in R} (n_k / n) Delta_k ;
followed by R plain retained-only FedAvg recovery rounds (default 20).

Deployable inputs only: the leaver's own data (D_u, its held-out split V_u), the global models it
received, M0; the retained clients' ordinary local updates. Never retraining models, oracle
memorization labels, test data or other clients' examples.
"""

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.fedavg import fedavg_aggregate
from src.model import build_model


@dataclass(frozen=True)
class MTCConfig:
    log_every: int = 5            # confidence-history logging period (rounds); development value
    log_from: int = 5             # first logged round
    beta: float = 1.0             # preservation weight
    lr: float = 1e-3
    momentum: float = 0.9
    steps: int = 400
    batch: int = 64
    recovery_rounds: int = 20
    selection: str = "history"    # "history" | "final_loss" (ablation)
    forget_set: str = "selected"  # "selected" | "all_correct" (ablation: no selection)
    preserve: bool = True         # ablation: False = no preservation term
    undiluted: bool = True        # ablation: False = plain FedAvg at weight p_u

    def as_dict(self):
        return asdict(self)


class MTCError(RuntimeError):
    pass


# --- 1. confidence history (client side, streaming) --------------------------------------------------
class ConfidenceHistory:
    """Running sum of p_theta_t(y_i | x_i) over logged global models; O(n_u) memory (float64)."""

    def __init__(self, n):
        self.sum = torch.zeros(n, dtype=torch.float64)
        self.count = 0
        self.rounds = []

    @torch.no_grad()
    def update(self, model, x, y, t, bs=2000):
        model.eval()
        p = torch.cat([torch.softmax(model(x[i:i + bs]).double(), 1)
                       .gather(1, y[i:i + bs, None])[:, 0] for i in range(0, len(y), bs)])
        self.sum += p.cpu()
        self.count += 1
        self.rounds.append(int(t))

    def mean(self):
        if self.count == 0:
            raise MTCError("empty confidence history")
        return self.sum / self.count


def logged_rounds(cfg, t_l):
    return [t for t in range(cfg.log_from, t_l + 1) if (t - cfg.log_from) % cfg.log_every == 0]


# --- 2-4. estimation, selection, targets ---------------------------------------------------------------
def k_hat(acc_D, acc_V, n_u, n_correct):
    """k_raw = (acc_D - acc_V) n_u; Python round() (half to even); clipped to [0, n_correct]."""
    k_raw = (float(acc_D) - float(acc_V)) * int(n_u)
    return int(min(max(round(k_raw), 0), int(n_correct))), k_raw


@torch.no_grad()
def m0_predictions(model, x, y, bs=2000):
    model.eval()
    logits = torch.cat([model(x[i:i + bs]).double() for i in range(0, len(y), bs)])
    return logits


def select(scores, correct, k):
    """Indices (ascending) of the k members of `correct` with the largest score; stable tie rule."""
    scores = np.asarray(scores, dtype=np.float64)
    cand = np.flatnonzero(np.asarray(correct, dtype=bool))
    if k <= 0 or len(cand) == 0:
        return np.zeros(0, dtype=np.int64)
    order = cand[np.argsort(-scores[cand], kind="stable")]
    return np.sort(order[:k])


def counterfactual_targets(logits, y):
    """y~_i = the highest-ranked class different from y_i (top-2 rule)."""
    t2 = logits.topk(2, 1).indices
    return torch.where(t2[:, 0] == y, t2[:, 1], t2[:, 0])


def plan(m0, x_u, y_u, x_v, y_v, history_mean, cfg):
    """Deterministic forget/preserve plan from leaver-local information only."""
    logits = m0_predictions(m0, x_u, y_u).cpu()
    y = y_u.cpu()
    correct = (logits.argmax(1) == y).numpy()
    acc_D = float(correct.mean())
    lv = m0_predictions(m0, x_v, y_v).cpu() if len(y_v) else None
    acc_V = float((lv.argmax(1) == y_v.cpu()).double().mean()) if lv is not None else float("nan")
    if not math.isfinite(acc_V):
        k, k_raw = 0, float("nan")                 # no held-out split: nothing is forgotten
    else:
        k, k_raw = k_hat(acc_D, acc_V, len(y), int(correct.sum()))
    if cfg.selection == "history":
        scores = (1.0 - history_mean).numpy()
    elif cfg.selection == "final_loss":
        scores = F.cross_entropy(logits, y, reduction="none").numpy()
    else:
        raise MTCError(f"unknown selection {cfg.selection!r}")
    if cfg.forget_set == "all_correct":
        S = np.flatnonzero(correct)
    else:
        S = select(scores, correct, k)
    targets = counterfactual_targets(logits, y)
    keep = np.setdiff1d(np.arange(len(y)), S)
    return {"S": S, "keep": keep, "targets": targets, "k_hat": k, "k_raw": k_raw, "acc_D": acc_D,
            "acc_V": acc_V, "n_correct": int(correct.sum()), "scores": scores}


# --- 5. leaver local step -------------------------------------------------------------------------------
def leaver_step(m0_state, x_u, y_u, pl, cfg, seed, device):
    """L_u = CE(S, y~) + beta CE(D_u \\ S, y); returns theta_u (CPU state) and stats."""
    model = build_model(seed=0)
    model.load_state_dict(m0_state, strict=True)
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum)
    g = torch.Generator().manual_seed(int(seed))
    S = torch.as_tensor(pl["S"], dtype=torch.long)
    K = torch.as_tensor(pl["keep"], dtype=torch.long)
    use_f, use_k = len(S) > 0, cfg.preserve and len(K) > 0
    xS, yS = (x_u[S.to(x_u.device)], pl["targets"][S].to(x_u.device)) if use_f else (None, None)
    xK, yK = (x_u[K.to(x_u.device)], y_u[K.to(y_u.device)]) if use_k else (None, None)
    losses = []
    for _ in range(cfg.steps if (use_f or use_k) else 0):
        L = 0.0
        # draw both index sets from the same CPU stream in a fixed order (reproducible on any device)
        i_f = torch.randint(0, len(S), (cfg.batch,), generator=g) if use_f else None
        i_k = torch.randint(0, len(K), (cfg.batch,), generator=g) if use_k else None
        if use_f:
            L = L + F.cross_entropy(model(xS[i_f.to(xS.device)]), yS[i_f.to(xS.device)])
        if use_k:
            L = L + cfg.beta * F.cross_entropy(model(xK[i_k.to(xK.device)]), yK[i_k.to(xK.device)])
        opt.zero_grad(set_to_none=True)
        L.backward()
        opt.step()
        losses.append(float(L.detach()))
    if losses and not all(math.isfinite(v) for v in losses):
        raise FloatingPointError("non-finite MTC leaver loss")
    st = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    return st, {"steps": len(losses), "used_forget": use_f, "used_preserve": use_k,
                "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None}


# --- 6. aggregation --------------------------------------------------------------------------------------
def aggregate(uploads, weights, leaver, theta_u, m0_state, p_u, undiluted=True):
    """FedAvg with the leaver's upload replaced by theta_u; undiluted adds (1 - p_u)(theta_u - M0)."""
    if not 0.0 < p_u < 1.0:
        raise MTCError(f"p_u must be in (0, 1), got {p_u}")
    ups = OrderedDict((c, (theta_u if c == str(leaver) else s)) for c, s in uploads.items())
    Fst = fedavg_aggregate(ups, dict(weights))
    if not undiluted:
        return Fst
    return OrderedDict((k, Fst[k] + (1.0 - p_u) * (theta_u[k] - m0_state[k])) for k in Fst)
