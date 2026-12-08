"""MTC-CFU generalisations for the N2 pilot (exploratory; n1/mtc_cfu.py is reused unchanged).

A variant is a schedule of departing-client ("leaver") rounds placed inside a fixed budget of
T_total = 21 unlearning rounds (the frozen method: 1 leaver round + 20 retained-only rounds).

Each leaver round j at total-round position t_j:
  * plan: "m0"     -> the frozen plan from M0 (k-hat, history selection, M0 top-2 targets), computed once;
          "replan" -> re-estimate from the CURRENT global model theta:
                      k_j = clip(round(n_u (acc_theta(D_u) - acc_theta(V_u))), 0, |C_theta|),
                      C_theta = examples theta still classifies correctly, selection by the same
                      confidence-history score, targets = theta's top-2 rule; k_j = 0 -> the leaver
                      does not participate in that round (adaptive participation);
          "dc"     -> the frozen plan with k := k-hat_DC (n1/mtc_dc.py, global allocation);
          "random" -> k-hat members of C drawn uniformly (selection control).
  * local step: K_j SGD steps of L = CE(S, y~) + beta * P(D_u \\ S), where P is
          "ce"  -> CE with true labels (frozen), or
          "kd"  -> KL(p_M0 || p_theta) on D_u \\ S (anchors the preserved examples to M0's predictions
                   instead of fitting them further).
  * aggregation: undiluted, relative to the round's start state theta_prev:
          theta_new = FedAvg(uploads with theta_u) + (1 - p_u)(theta_u - theta_prev).
All other rounds are plain retained-only FedAvg rounds. Deployable inputs only (leaver data, its held-out
split, received global models, M0, ordinary retained updates); retraining models are never read here.
"""
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from n1 import mtc_cfu as mtc
from src.model import build_model


@dataclass(frozen=True)
class Variant:
    name: str
    rounds: tuple = (1,)              # total-round positions of leaver rounds (1 = global round T_l + 1)
    steps: tuple = (400,)             # K per leaver round
    plans: tuple = ("m0",)            # plan rule per leaver round
    preserve: str = "ce"              # "ce" | "kd" | "none"
    beta: float = 1.0
    total: int = 21
    note: str = ""

    def as_dict(self):
        return asdict(self)


def _cpu(st):
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in st.items())


@torch.no_grad()
def _logits(state, x, dev, bs=2000):
    m = build_model(seed=0)
    m.load_state_dict(OrderedDict((k, v.to(dev)) for k, v in state.items()), strict=True)
    m.to(dev).eval()
    return torch.cat([m(x[i:i + bs]).double() for i in range(0, len(x), bs)]).cpu()


def replan(state, x_u, y_u, x_v, y_v, scores, dev):
    """Residual plan from the current global model (leaver-local quantities only)."""
    lu = _logits(state, x_u, dev)
    y = y_u.cpu()
    correct = (lu.argmax(1) == y).numpy()
    acc_D = float(correct.mean())
    acc_V = float((_logits(state, x_v, dev).argmax(1) == y_v.cpu()).double().mean()) if len(y_v) else float("nan")
    if not math.isfinite(acc_V):
        k, k_raw = 0, float("nan")
    else:
        k, k_raw = mtc.k_hat(acc_D, acc_V, len(y), int(correct.sum()))
    S = mtc.select(scores, correct, k)
    targets = mtc.counterfactual_targets(lu, y)
    keep = np.setdiff1d(np.arange(len(y)), S)
    return {"S": S, "keep": keep, "targets": targets, "k_hat": k, "k_raw": k_raw, "acc_D": acc_D,
            "acc_V": acc_V, "n_correct": int(correct.sum()), "scores": scores}


def random_plan(base, seed):
    """Same k-hat and targets as the frozen plan; S drawn uniformly from C (selection control)."""
    correct = np.zeros(len(base["scores"]), bool)
    rng = np.random.default_rng([int(seed), 7701])
    # C is recovered from the frozen plan's inputs: members of C are the examples M0 classifies correctly
    correct[base["C"]] = True
    cand = np.flatnonzero(correct)
    S = np.sort(rng.choice(cand, size=min(base["k_hat"], len(cand)), replace=False)) if base["k_hat"] > 0 else \
        np.zeros(0, np.int64)
    return dict(base, S=S, keep=np.setdiff1d(np.arange(len(correct)), S))


def leaver_step(start_state, x_u, y_u, pl, steps, preserve, beta, seed, dev, m0_logits=None, lr=1e-3,
                momentum=0.9, batch=64):
    """Frozen leaver step (n1.mtc_cfu.leaver_step) when preserve == 'ce'; otherwise the same sampling
    stream with the preservation term replaced."""
    if preserve == "ce":
        cfg = mtc.MTCConfig(steps=int(steps), beta=float(beta))
        return mtc.leaver_step(start_state, x_u, y_u, pl, cfg, seed, dev)
    model = build_model(seed=0)
    model.load_state_dict(start_state, strict=True)
    model.to(dev).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    g = torch.Generator().manual_seed(int(seed))
    S = torch.as_tensor(pl["S"], dtype=torch.long)
    K = torch.as_tensor(pl["keep"], dtype=torch.long)
    use_f, use_k = len(S) > 0, preserve != "none" and len(K) > 0
    xS, yS = (x_u[S.to(x_u.device)], pl["targets"][S].to(x_u.device)) if use_f else (None, None)
    xK = x_u[K.to(x_u.device)] if use_k else None
    pK = torch.softmax(m0_logits[K], 1).float().to(dev) if use_k else None
    losses = []
    for _ in range(int(steps) if (use_f or use_k) else 0):
        L = 0.0
        i_f = torch.randint(0, len(S), (batch,), generator=g) if use_f else None
        i_k = torch.randint(0, len(K), (batch,), generator=g) if use_k else None
        if use_f:
            L = L + F.cross_entropy(model(xS[i_f.to(xS.device)]), yS[i_f.to(xS.device)])
        if use_k:
            lp = F.log_softmax(model(xK[i_k.to(xK.device)]), 1)
            L = L + beta * F.kl_div(lp, pK[i_k.to(dev)], reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        L.backward()
        opt.step()
        losses.append(float(L.detach()))
    if losses and not all(math.isfinite(v) for v in losses):
        raise FloatingPointError("non-finite N2 leaver loss")
    st = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    return st, {"steps": len(losses), "used_forget": use_f, "used_preserve": use_k,
                "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None}


def aggregate(uploads, weights, leaver, theta_u, prev_state, p_u):
    """Undiluted aggregation relative to the round's start state (identical to n1 for prev = M0)."""
    return mtc.aggregate(uploads, weights, leaver, theta_u, prev_state, p_u, True)
