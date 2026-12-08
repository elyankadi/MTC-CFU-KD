"""MNSE: Membership-calibrated Null-Space Erasure (N1 candidate; NOT a published method).

Specification: n1/MNSE_SPEC.md. One erasure phase starting from M0, then plain retained FedAvg
recovery (the leaver is offline after the erasure phase):

  outer e = 1..E_max:
    retained clients: m minibatch gradients (size b, true labels) at theta -> G (P x r)
    server: U = orthonormal basis of range(G) (numerical rank, tolerance rtol)
    inner k = 1..K_in:
      leaver: Gamma, tau = z*SE on V_chk;  Gamma < -tau -> STOP "overshoot_negative" (flagged);
              |Gamma| <= tau -> STOP "within_tolerance"
      leaver: per-example losses (no grad) on D_u and V_dir -> quantile targets t_i and weights
              w_i = omega_i [t_i - l_i]_+   (DETACHED constants)
      leaver: h = grad_theta sum_i w_i l_i(theta) = sum_i w_i grad l_i      (one backward pass)
      server: d = h - U (U^T h);  ||d||/||h|| < min_norm_ratio -> STOP "projected_norm_collapse"
      step:   theta'' = theta + lam d/||d||,  lam = eta min(1, (Gamma - tau)/s)
              accepted iff ACC(V_chk) drop <= guard AND retained-subsample loss rise <= guard_r
              (else halve <= 2x, then STOP "guard")
  then 20 plain FedAvg rounds on the retained clients (rc1.trajectories.retained_only).

V_dir enters only through scalar loss quantiles; V_chk only through Gamma/SE and the accuracy
guard; no gradient of any V_u example is ever taken. The CIFAR-10 test split is never used.
Ablations: weights="uniform" (w_i = omega_i; SFU/OrthoGrad-style direction), project=False (QMR).
"""

import math
from collections import OrderedDict
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from n1 import mcgr
from n1.pga import n1_derive_seed


@dataclass(frozen=True)
class MNSEConfig:
    weights: str = "quantile"      # "quantile" | "uniform"
    project: bool = True
    m_per_client: int = 28         # minibatch gradients per retained client per refresh
    batch: int = 32
    rank_rtol: float = 1e-4        # keep singular values > rtol * s_max
    z: float = 2.0
    n_boot: int = 200
    eta: float = 0.05              # max L2 step; development rule may raise it (MNSE_SPEC 4)
    s: float = 0.1
    e_max: int = 20
    k_in: int = 3
    guard: float = 0.02            # max ACC(V_chk) drop per step
    guard_r: float = 0.01          # max retained-subsample CE rise per step (nats)
    halvings: int = 2
    min_norm_ratio: float = 0.05
    n_rguard: int = 4096

    def as_dict(self):
        return asdict(self)


# --- flat parameter vectors ---------------------------------------------------------------------
def _names_shapes(state):
    return [(k, tuple(v.shape)) for k, v in state.items()]


def flat(state_like, names):
    return torch.cat([state_like[k].reshape(-1).double() for k, _ in names])


def unflat(vec, names, like):
    out, i = OrderedDict(), 0
    for k, shp in names:
        n = int(np.prod(shp)) if shp else 1
        out[k] = vec[i:i + n].reshape(shp).to(like[k].dtype)
        i += n
    return out


def _check_keys(model, state):
    pn = [n for n, _ in model.named_parameters()]
    if pn != list(state.keys()):
        raise RuntimeError("state keys differ from model parameter names (buffers present?)")


# --- leaver side --------------------------------------------------------------------------------
def quantile_targets(lD, wD, lV):
    """t_i = Q_V(F_D(l_i)): class-reweighted mid-rank CDF of member losses (weights wD, sum 1)
    mapped through the empirical quantile function of the V_dir losses (plotting positions
    (k-0.5)/m, linear interpolation, clamped at the ends). All inputs detached; float64."""
    lD, wD, lV = lD.detach().double(), wD.detach().double(), lV.detach().double()
    order = torch.argsort(lD, stable=True)
    ws = wD[order] / wD.sum()
    mid = torch.cumsum(ws, 0) - ws / 2
    u = torch.empty_like(lD)
    u[order] = mid
    sv, _ = torch.sort(lV)
    m = len(sv)
    pos = (torch.arange(m, dtype=torch.float64, device=sv.device) + 0.5) / m
    j = torch.clamp(torch.searchsorted(pos, u), 1, m - 1)
    x0, x1, y0, y1 = pos[j - 1], pos[j], sv[j - 1], sv[j]
    t = y0 + (y1 - y0) * torch.clamp((u - x0) / (x1 - x0), 0.0, 1.0)
    t = torch.where(u <= pos[0], sv[0], t)
    t = torch.where(u >= pos[-1], sv[-1], t)
    return t


def member_weights(lD, wD, lV, mode):
    """Detached per-example weights w_i >= 0."""
    if mode == "uniform":
        return wD.detach().double().clone()
    if mode != "quantile":
        raise ValueError(mode)
    t = quantile_targets(lD, wD, lV)
    return (wD.detach().double() * torch.clamp(t - lD.detach().double(), min=0.0))


def weighted_grad(state, x, y, w, device, bs=1000):
    """h = grad_theta sum_i w_i CE_i(theta) with w a DETACHED constant (float64 flat vector).
    Equal to sum_i w_i grad CE_i by linearity."""
    if w.requires_grad:
        raise RuntimeError("weights must be detached")
    m = mcgr._model(state, device, True)
    _check_keys(m, state)
    params = list(m.parameters())
    acc = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    wf = w.detach().to(device)
    for i in range(0, len(y), bs):
        out = m(x[i:i + bs])
        li = F.cross_entropy(out.double(), y[i:i + bs], reduction="none")
        loss = (wf[i:i + bs] * li).sum()
        for a, g in zip(acc, torch.autograd.grad(loss, params)):
            a += g.double()
    return torch.cat([a.reshape(-1) for a in acc])


# --- retained side (server-side subspace) -------------------------------------------------------
class RetainedData:
    """Retained clients' training tensors (sketch) and a fixed seeded guard subsample."""

    def __init__(self, dataset, manifest, seed, device, n_rguard=4096):
        from src.data import retained_client_ids
        self.ids = [str(c) for c in retained_client_ids(manifest)]
        self.idx = {c: np.asarray(manifest["clients"][c]["train"], dtype=np.int64)
                    for c in self.ids}
        self.dataset, self.device, self.seed = dataset, device, int(seed)
        allr = np.concatenate([self.idx[c] for c in self.ids])
        rng = np.random.default_rng(n1_derive_seed(self.seed, "n1_mnse_rguard"))
        g = np.sort(rng.choice(allr, min(n_rguard, len(allr)), replace=False))
        self.xg, self.yg = mcgr._tensors(dataset, g, device)

    def sketch(self, state, m_per_client, batch, tag):
        """(P x r) float32 matrix of minibatch mean-CE gradients, m_per_client per client."""
        model = mcgr._model(state, self.device, True)
        _check_keys(model, state)
        params = list(model.parameters())
        P = sum(p.numel() for p in params)
        G = torch.empty((P, m_per_client * len(self.ids)), dtype=torch.float32,
                        device=self.device)
        col = 0
        for c in self.ids:
            rng = np.random.default_rng(n1_derive_seed(self.seed, f"n1_mnse_sketch|{tag}|{c}"))
            need = m_per_client * batch
            pick = rng.choice(self.idx[c], need, replace=len(self.idx[c]) < need)
            x, y = mcgr._tensors(self.dataset, pick, self.device)
            for b in range(m_per_client):
                sl = slice(b * batch, (b + 1) * batch)
                loss = F.cross_entropy(model(x[sl]), y[sl])
                gs = torch.autograd.grad(loss, params)
                G[:, col] = torch.cat([g.reshape(-1) for g in gs])
                col += 1
        return G

    @torch.no_grad()
    def guard_loss(self, state):
        m = mcgr._model(state, self.device, False)
        l, _ = mcgr.per_sample(m, self.xg, self.yg)
        return float(l.mean())


def basis(G, rtol):
    """Orthonormal basis (float64, P x k) of the numerical range of G, robust to rank deficiency:
    eigendecomposition of the Gram matrix, singular values s_j > rtol * s_max kept, then QR
    re-orthonormalisation. Returns (U, info)."""
    G64 = G.double()
    gram = G64.T @ G64
    ev, V = torch.linalg.eigh(gram)
    s = torch.sqrt(torch.clamp(ev, min=0.0))
    smax = float(s.max()) if len(s) else 0.0
    keep = s > rtol * smax if smax > 0 else torch.zeros_like(s, dtype=torch.bool)
    k = int(keep.sum())
    info = {"columns": int(G.shape[1]), "rank": k, "s_max": smax,
            "s_min_kept": float(s[keep].min()) if k else 0.0}
    if k == 0:
        return None, info
    U = G64 @ (V[:, keep] / s[keep])
    del G64
    U, _ = torch.linalg.qr(U)
    info["orth_err"] = float((U.T @ U - torch.eye(k, dtype=U.dtype, device=U.device)).abs().max())
    return U, info


def project_out(h, U):
    if U is None:
        return h.clone()
    return h - U @ (U.T @ h)


# --- erasure phase ------------------------------------------------------------------------------
@torch.no_grad()
def _losses(state, L, device):
    m = mcgr._model(state, device, False)
    lD, _ = mcgr.per_sample(m, L.xD, L.yD)
    lV, _ = mcgr.per_sample(m, L.xVd, L.yVd)
    return lD, lV


@torch.no_grad()
def _acc_vchk(state, L, device):
    m = mcgr._model(state, device, False)
    _, c = mcgr.per_sample(m, L.xVc, L.yVc)
    return float(c.mean())


def erase(state0, L, R, cfg, device, gen, grad_fn=None):
    """Erasure phase from state0. Returns (state, log). `grad_fn` (tests only) replaces
    weighted_grad; it must receive only the member tensors."""
    grad_fn = grad_fn or weighted_grad
    names = _names_shapes(state0)
    cur = OrderedDict((k, v.detach().clone().to(device)) for k, v in state0.items())
    log = {"config": cfg.as_dict(), "outer": [], "steps": 0, "status": None,
           "comm": {"retained_vectors_up": 0, "leaver_vectors_up": 0, "server_vectors_down": 0,
                    "round_trips": 0}}
    P = sum(int(np.prod(s)) for _, s in names)
    disp_since_refresh = None
    status = None
    for e in range(cfg.e_max):
        rec = {"e": e, "inner": []}
        U = None
        if cfg.project:
            G = R.sketch(cur, cfg.m_per_client, cfg.batch, f"e{e}")
            U, rec["basis"] = basis(G, cfg.rank_rtol)
            del G
            log["comm"]["retained_vectors_up"] += cfg.m_per_client * len(R.ids)
            if disp_since_refresh is not None and U is not None:
                dn = float(disp_since_refresh.norm())
                rec["stale_frac_prev_disp_in_new_span"] = (
                    float((U.T @ disp_since_refresh).norm()) / dn if dn > 0 else 0.0)
        disp_since_refresh = torch.zeros(P, dtype=torch.float64, device=device)
        for k in range(cfg.k_in):
            gp = mcgr.gap(cur, L, device, cfg.n_boot, gen)
            tau, G_ = cfg.z * gp["SE"], gp["Gamma"]
            ent = {"k": k, "Gamma": G_, "tau": tau, "acc_Vchk": gp["acc_Vchk"]}
            rec["inner"].append(ent)
            if G_ < -tau:
                status = "overshoot_negative"
                break
            if G_ <= tau:
                status = "within_tolerance"
                break
            lD, lV = _losses(cur, L, device)
            w = member_weights(lD, L.wD, lV, cfg.weights)
            ent["w_active_frac"] = float((w > 0).double().mean())
            ws = float(w.sum())
            ent["w_neff_frac"] = (ws * ws / float((w * w).sum()) / len(w)) if ws > 0 else 0.0
            if ws <= 0:
                status = "no_active_members"
                break
            h = grad_fn(cur, L.xD, L.yD, w, device)
            log["comm"]["leaver_vectors_up"] += 1
            d = project_out(h, U)
            log["comm"]["server_vectors_down"] += 1
            log["comm"]["round_trips"] += 1
            hn, dn = float(h.norm()), float(d.norm())
            ent["norm_ratio"] = dn / hn if hn > 0 else 0.0
            if not (math.isfinite(dn) and hn > 0 and dn > 0) or ent["norm_ratio"] < cfg.min_norm_ratio:
                status = "projected_norm_collapse"
                break
            u = d / dn
            lam = cfg.eta * min(1.0, (G_ - tau) / cfg.s)
            base_acc, base_r = gp["acc_Vchk"], R.guard_loss(cur)
            accepted, cand = False, None
            for _ in range(cfg.halvings + 1):
                cand = unflat(flat(cur, names) + lam * u, names, cur)
                a_c, r_c = _acc_vchk(cand, L, device), R.guard_loss(cand)
                if a_c >= base_acc - cfg.guard and r_c - base_r <= cfg.guard_r:
                    accepted = True
                    ent.update(step=lam, acc_Vchk_after=a_c, rguard_delta=r_c - base_r)
                    break
                lam /= 2.0
            ent["accepted"] = accepted
            if not accepted:
                status = "guard"
                break
            cur = cand
            disp_since_refresh += lam * u
            log["steps"] += 1
        log["outer"].append(rec)
        if status is not None:
            break
    if status is None:
        gp = mcgr.gap(cur, L, device, cfg.n_boot, gen)
        tau = cfg.z * gp["SE"]
        status = ("within_tolerance" if abs(gp["Gamma"]) <= tau else
                  "overshoot_negative" if gp["Gamma"] < -tau else "budget")
        log["final_gap"] = gp
    log["status"] = status
    log["comm"]["bytes_float32"] = 4 * P * (log["comm"]["retained_vectors_up"]
                                            + log["comm"]["leaver_vectors_up"]
                                            + log["comm"]["server_vectors_down"])
    return OrderedDict((k, v.detach().cpu()) for k, v in cur.items()), log
