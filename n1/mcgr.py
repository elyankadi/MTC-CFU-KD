"""MCGR: Membership-Constrained, Gated Recovery (N1 candidate algorithm; NOT a published method).

Specification: n1/MCGR_SPEC.md (sections 2-4). Summary of one recovery round t:

  1. Retained step (unchanged FedAvg, src.retrain.retrain_round):  Delta_t.
  2. Gate (per layer l, leaver contrast c_t = c(theta_t)):
        a_l = <c_t^l, Delta_t^l>;  if a_l < 0 and Gamma(theta_t) >= -tau:
        Delta_t^l <- Delta_t^l - a_l c_t^l / ||c_t^l||^2          (=> <c_t^l, Delta~^l> >= 0)
  3. theta' = theta_t + Delta~_t
  4. Restoration (leaver, local, at theta'), k = 1..K_max, while |Gamma(theta')| > tau:
        sign = +1 if Gamma > tau (under-forgetting) else -1 (over-forgetting)
        step = eta_c * min(1, (|Gamma| - tau) / s)               (bounded)
        theta' <- theta' + sign * step * c(theta') / ||c(theta')||
        accepted only if ACC(theta'; V_chk) does not drop by more than GUARD (else halve, <= 2x)
  5. theta_{t+1} = theta'

  Gamma(theta) = CE(theta; V_chk) - sum_c pi_c CE_c(theta; D_u)      (class-reweighted gap)
  c(theta)     = grad[ sum_c pi_c CE_c(theta; D_u) ] - grad[ CE(theta; V_dir) ]  ( ~ -grad Gamma)
  tau          = z * SE_bootstrap(Gamma),   pi_c = class shares of V_u (V_dir u V_chk)

D_u: leaver training split (members); V_u: leaver validation split, never used in FL training,
split once (stratified, seeded) into V_dir (directions) and V_chk (gap test, guard).
Ablation switches: gate, restore, class_reweight, bounded (proportional step + guard).
"""

import math
from collections import OrderedDict
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from src.data import MEAN, STD
from src.model import CNN3

from n1.pga import n1_derive_seed


@dataclass(frozen=True)
class MCGRConfig:
    gate: bool = True
    restore: bool = True
    class_reweight: bool = True
    bounded: bool = True
    z: float = 2.0
    eta_c: float = 0.05         # max L2 length of one restoration step (frozen in MCGR_SPEC.md)
    s: float = 0.1              # loss scale of the proportional step
    k_max: int = 3
    guard: float = 0.02         # max allowed drop of ACC(V_chk) per restoration step
    halvings: int = 2
    n_boot: int = 200
    direction: str = "orth"

    def as_dict(self):
        return asdict(self)


def group_of(name):
    """Layer group of a parameter: module path ('encoder.4', 'projection', 'head')."""
    return name.rsplit(".", 1)[0]


# --- leaver data ---------------------------------------------------------------------------------
def _tensors(dataset, idx, device):
    idx = np.asarray(idx, dtype=np.int64)
    img = torch.from_numpy(dataset.images[idx].reshape(-1, 3, 32, 32).copy()).float() / 255.0
    x = (img - MEAN.view(1, 3, 1, 1)) / STD.view(1, 3, 1, 1)
    y = torch.from_numpy(np.asarray(dataset.labels)[idx].copy()).long()
    return x.to(device), y.to(device)


def split_val(val_idx, labels, seed):
    """Stratified, seeded 50/50 split of the leaver's validation indices -> (V_dir, V_chk)."""
    rng = np.random.default_rng(n1_derive_seed(int(seed), "n1_mcgr_split"))
    val_idx = np.asarray(sorted(int(i) for i in val_idx), dtype=np.int64)
    lab = np.asarray(labels)[val_idx]
    d, c = [], []
    for k in np.unique(lab):
        ii = val_idx[lab == k]
        ii = ii[rng.permutation(len(ii))]
        h = len(ii) // 2
        d.extend(ii[:h].tolist())
        c.extend(ii[h:].tolist())
    if set(d) & set(c):
        raise RuntimeError("V_dir and V_chk overlap")
    return sorted(d), sorted(c)


class LeaverData:
    """Leaver-local tensors: D_u (members), V_dir and V_chk (non-members), member weights."""

    def __init__(self, dataset, manifest, seed, device, class_reweight=True):
        leaver = str(manifest["leaver"]["client_id"])
        cl = manifest["clients"][leaver]
        self.dir_idx, self.chk_idx = split_val(cl["val"], dataset.labels, seed)
        self.xD, self.yD = _tensors(dataset, cl["train"], device)
        self.xVd, self.yVd = _tensors(dataset, self.dir_idx, device)
        self.xVc, self.yVc = _tensors(dataset, self.chk_idx, device)
        yv = torch.cat([self.yVd, self.yVc])
        self.wD = member_weights(self.yD, yv, class_reweight)
        self.class_reweight = class_reweight

    def sizes(self):
        return {"D_u": len(self.yD), "V_dir": len(self.yVd), "V_chk": len(self.yVc)}


def member_weights(yD, yV, class_reweight=True):
    """w_i = pi_{y_i} / n_{y_i} (pi = class shares of V_u, renormalised over classes present in
    D_u), or 1/n without class reweighting. Sums to 1."""
    n = len(yD)
    if not class_reweight:
        return torch.full((n,), 1.0 / n, dtype=torch.float64, device=yD.device)
    w = torch.zeros(n, dtype=torch.float64, device=yD.device)
    classes = torch.unique(yD)
    pis = {int(k): float((yV == k).double().mean()) for k in classes}
    tot = sum(pis.values())
    if tot <= 0:
        raise RuntimeError("no V_u class overlaps D_u")
    for k in classes:
        m = yD == k
        w[m] = (pis[int(k)] / tot) / float(m.sum())
    return w


# --- model helpers -------------------------------------------------------------------------------
def _model(state, device, grad):
    with torch.random.fork_rng(devices=[]):
        m = CNN3(num_classes=10, feature_dim=256)
    m.load_state_dict(state, strict=True)
    m.to(device)
    m.eval()                       # GroupNorm only: train/eval identical; no dropout
    m.requires_grad_(grad)
    return m


@torch.no_grad()
def per_sample(model, x, y, bs=2000):
    ls, cs = [], []
    for i in range(0, len(y), bs):
        out = model(x[i:i + bs])
        ls.append(F.cross_entropy(out, y[i:i + bs], reduction="none").double())
        cs.append((out.argmax(1) == y[i:i + bs]).double())
    return torch.cat(ls), torch.cat(cs)


def gap(state, L, device, n_boot=200, gen=None):
    """Gamma (class-reweighted loss gap), bootstrap SE, ACC(V_chk), weighted ACC(D_u)."""
    m = _model(state, device, False)
    lD, cD = per_sample(m, L.xD, L.yD)
    lV, cV = per_sample(m, L.xVc, L.yVc)
    w = L.wD
    G = float(lV.mean() - (w * lD).sum())
    g = gen if gen is not None else torch.Generator(device="cpu").manual_seed(0)
    nD, nV = len(lD), len(lV)
    iD = torch.randint(0, nD, (n_boot, nD), generator=g).to(device)
    iV = torch.randint(0, nV, (n_boot, nV), generator=g).to(device)
    wb = w[iD]
    bD = (wb * lD[iD]).sum(1) / wb.sum(1)
    bV = lV[iV].mean(1)
    se = float((bV - bD).std())
    return {"Gamma": G, "SE": se, "acc_Vchk": float(cV.mean()),
            "acc_D_w": float((w * cD).sum())}


def _grads(state, L, device, bs=2000):
    """(g_D, g_V): grad of sum_i w_i CE_i(D_u) and of mean CE(V_dir), float64 OrderedDicts."""
    m = _model(state, device, True)
    names = [n for n, _ in m.named_parameters()]
    params = list(m.parameters())
    gD = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    gV = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    for i in range(0, len(L.yD), bs):
        loss = (L.wD[i:i + bs].float() * F.cross_entropy(m(L.xD[i:i + bs]), L.yD[i:i + bs],
                                                          reduction="none")).sum()
        for a, gi in zip(gD, torch.autograd.grad(loss, params)):
            a += gi.double()
    nv = len(L.yVd)
    for i in range(0, nv, bs):
        loss = F.cross_entropy(m(L.xVd[i:i + bs]), L.yVd[i:i + bs], reduction="sum") / nv
        for a, gi in zip(gV, torch.autograd.grad(loss, params)):
            a += gi.double()
    return OrderedDict(zip(names, gD)), OrderedDict(zip(names, gV))


def contrast(state, L, device, bs=2000, direction="orth"):
    """Membership direction.
    raw : c = g_D - g_V                       (the diagnostic contrast; ~ -grad Gamma)
    orth: c = g_D - [<g_D, g_V>]_+ / ||g_V||^2 * g_V
          (member-loss gradient with its shared-generalisation component along the
           non-member gradient removed: moving along +c raises the member loss while leaving
           the non-member loss unchanged to first order; frozen choice, MCGR_SPEC.md 2.3)."""
    gD, gV = _grads(state, L, device, bs)
    if direction == "raw":
        return OrderedDict((k, gD[k] - gV[k]) for k in gD)
    a = sum(float((gD[k] * gV[k]).sum()) for k in gD)
    n2 = sum(float((gV[k] ** 2).sum()) for k in gV)
    coef = a / n2 if (a > 0 and n2 > 0) else 0.0
    return OrderedDict((k, gD[k] - coef * gV[k]) for k in gD)


def _norm(d):
    return math.sqrt(sum(float((v.double() ** 2).sum()) for v in d.values()))


# --- the two MCGR operators ----------------------------------------------------------------------
def gate_update(delta, c):
    """Per-layer sign-aware projection. delta, c: OrderedDicts over the same parameter names.
    Returns (gated delta, per-group record). Guarantees <c^l, delta~^l> >= 0 for every group."""
    groups = OrderedDict()
    for k in delta:
        groups.setdefault(group_of(k), []).append(k)
    out = OrderedDict((k, v.clone()) for k, v in delta.items())
    rec = {}
    for gname, ks in groups.items():
        a = sum(float((c[k] * delta[k].double()).sum()) for k in ks)
        n2 = sum(float((c[k] ** 2).sum()) for k in ks)
        d2 = sum(float((delta[k].double() ** 2).sum()) for k in ks)
        removed = 0.0
        if a < 0 and n2 > 0:
            for k in ks:
                out[k] = (delta[k].double() - (a / n2) * c[k]).to(delta[k].dtype)
            removed = (a * a / n2) / d2 if d2 > 0 else 0.0
        rec[gname] = {"a": a, "frac_energy_removed": removed}
    return out, rec


def restore(state, L, cfg, device, gen):
    """Constraint restoration at `state` (leaver-local). Returns (new state, log list)."""
    log = []
    cur = OrderedDict((k, v.clone()) for k, v in state.items())
    for k in range(cfg.k_max):
        gp = gap(cur, L, device, cfg.n_boot, gen)
        tau = cfg.z * gp["SE"]
        G = gp["Gamma"]
        entry = {"k": k, "Gamma": G, "tau": tau, "acc_Vchk": gp["acc_Vchk"]}
        if abs(G) <= tau:
            entry["stop"] = "within_tolerance"
            log.append(entry)
            break
        sign = 1.0 if G > tau else -1.0
        step = cfg.eta_c * (min(1.0, (abs(G) - tau) / cfg.s) if cfg.bounded else 1.0)
        c = contrast(cur, L, device, direction=cfg.direction)
        cn = _norm(c)
        if cn == 0:
            entry["stop"] = "zero_contrast"
            log.append(entry)
            break
        accepted = False
        for h in range(cfg.halvings + 1 if cfg.bounded else 1):
            cand = OrderedDict((n, (cur[n].double() + sign * step * c[n] / cn).to(cur[n].dtype))
                               for n in cur)
            if not cfg.bounded:
                accepted = True
                break
            m = _model(cand, device, False)
            _, cV = per_sample(m, L.xVc, L.yVc)
            if float(cV.mean()) >= gp["acc_Vchk"] - cfg.guard:
                accepted = True
                break
            step /= 2.0
        entry.update(sign=sign, step=step if accepted else 0.0, contrast_norm=cn,
                     accepted=accepted)
        log.append(entry)
        if not accepted:
            entry["stop"] = "guard"
            break
        cur = cand
    return cur, log


def mcgr_round(theta_t, new_state, L, cfg, device, gen):
    """Apply gate + restoration to one round: theta_t (before) and new_state (FedAvg after)."""
    rec = {}
    delta = OrderedDict((k, new_state[k] - theta_t[k]) for k in theta_t)
    if cfg.gate:
        g0 = gap(theta_t, L, device, cfg.n_boot, gen)
        rec["gap_before"] = g0
        if g0["Gamma"] >= -cfg.z * g0["SE"]:
            c = contrast(theta_t, L, device, direction=cfg.direction)
            delta, rec["gate"] = gate_update(delta, c)
            rec["gate_cos_c_delta"] = (sum(float((c[k] * (new_state[k] - theta_t[k]).double())
                                                 .sum()) for k in c)
                                       / (_norm(c) * _norm(OrderedDict(
                                           (k, new_state[k] - theta_t[k]) for k in c)) + 1e-30))
    nxt = OrderedDict((k, theta_t[k] + delta[k]) for k in theta_t)
    if cfg.restore:
        nxt, rec["restore"] = restore(nxt, L, cfg, device, gen)
    return nxt, rec
