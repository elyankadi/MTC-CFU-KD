"""VeriFi erroneous-memory markers (vEM) for the N1 CFU pipeline.

Paper: X. Gao et al., "VeriFi: Towards Verifiable Federated Unlearning", IEEE TDSC 21(6), 2024
(arXiv 2205.12709). No official code was found; this follows the paper as transcribed in the
validated repository's spec/vem.yaml (rows V1-V30, study rows VS1-VS24) and the frozen pilot
specification n1/VEM_PILOT_SPEC.md.

Marking (V8-V13), by the leaver in its last training round T_l, from M_pre (the global model it
downloads at the start of that round, V9):
  1. rank D_u by cross-entropy under M_pre (true labels); pool = top kappa% (V8);
  2. markers V = pool examples of the pool's majority class (V10);
  3. erroneous label y~ = the label M_pre predicts most often on V (V12); must differ (M3);
  4. fine-tune M_pre on (D_u \\ V) u V(relabelled y~) for T_ft passes with the ordinary local
     optimizer (V13, V15); the result replaces the leaver's ordinary round-T_l upload (V4).
Checking (V16-V19, VS3-VS4, VS10): per-marker cross-entropy toward y~ (float64),
  D = mean_j[l_j(M_pre) - l_j(M0)] (depth), R_c = mean_j[l_j(M_c) - l_j(M0)],
  V^on_c = R_c / D (0 at M0, 1 at the pre-marking level), bootstrap bounds L_c, U_c over
  control markers (each with its three losses), level zeta/|C|, degenerate resamples count as
  -inf (L) / +inf (U).
V = V_ctrl u V_audit, a seeded split independent of any loss (VS1). The CFU engine never sees
any quantity computed here (independence, VS18): CFU uses no labels and receives no evidence.
"""

import math
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.client import make_local_optimizer
from src.fedavg import fedavg_aggregate
from src.model import build_model

from n1 import mcgr
from n1.pga import n1_derive_seed

# Preregistered marking candidates (kappa_EM %, T_ft passes), tried in this order (kappa slowest).
CANDIDATES = ((10, 1), (10, 2), (10, 5), (5, 1), (5, 2), (5, 5), (20, 1), (20, 2), (20, 5))
STRUCTURAL = ("NO_MARKERS", "LABEL_NOT_ERRONEOUS", "EMPTY_CONTROL_SET",
              "NONFINITE_REFERENCE_LOSS")


@dataclass(frozen=True)
class VEMConfig:
    kappa_pct: float
    t_ft: int
    m_min: int = 10              # control markers (PD-4 provisional)
    delta_mark: float = 0.1      # minimum mean depth in nats (PD-4 provisional)
    zeta: float = 0.10           # within-run robustness level (PD-1)
    n_checkpoints: int = 4       # |C| = {5, 10, 15, 20}
    n_boot: int = 5000           # VS10
    batch_size: int = 64

    @property
    def level(self):
        return self.zeta / self.n_checkpoints

    def as_dict(self):
        return asdict(self)


class VEMError(RuntimeError):
    pass


def _argmax_count(values):
    """Most frequent value; ties broken by the smallest value (deterministic, PD-18 rule)."""
    c = Counter(int(v) for v in values)
    top = max(c.values())
    return min(k for k, n in c.items() if n == top)


# --- marker construction ---------------------------------------------------------------------------
def select_markers(losses, preds, labels, train_idx, kappa_pct):
    """V8-V12. Inputs aligned with the leaver's manifest 'train' list (local positions).

    Returns {"pool": local positions, "markers": local positions (ascending), "marker_idx":
    CIFAR-10 indices, "cls", "y_tilde", "codes": structural failure codes}."""
    losses = np.asarray(losses, dtype=np.float64)
    preds, labels = np.asarray(preds), np.asarray(labels)
    train_idx = np.asarray(train_idx)
    n = len(losses)
    if not (len(preds) == len(labels) == len(train_idx) == n):
        raise VEMError("misaligned marker-selection inputs")
    k = int(math.ceil(float(kappa_pct) / 100.0 * n))
    out = {"pool": [], "markers": [], "marker_idx": [], "cls": None, "y_tilde": None,
           "codes": []}
    if k <= 0 or n == 0:
        out["codes"].append("NO_MARKERS")
        return out
    order = np.lexsort((np.arange(n), -losses))          # loss descending, position ascending
    pool = np.sort(order[:k])
    cls = _argmax_count(labels[pool])
    markers = pool[labels[pool] == cls]
    y_t = _argmax_count(preds[markers])
    out.update(pool=pool.tolist(), markers=markers.tolist(),
               marker_idx=train_idx[markers].tolist(), cls=int(cls), y_tilde=int(y_t))
    if len(markers) == 0:
        out["codes"].append("NO_MARKERS")
    if y_t == cls:
        out["codes"].append("LABEL_NOT_ERRONEOUS")
    return out


def split_markers(marker_idx, seed):
    """VS1: seeded 50/50 split of the CIFAR-10 marker indices; independent of every loss.
    V_ctrl gets ceil(m/2)."""
    idx = np.asarray(sorted(int(i) for i in marker_idx), dtype=np.int64)
    rng = np.random.default_rng(n1_derive_seed(int(seed), "n1_vem_split"))
    perm = idx[rng.permutation(len(idx))]
    h = len(idx) - len(idx) // 2
    ctrl, audit = sorted(perm[:h].tolist()), sorted(perm[h:].tolist())
    if set(ctrl) & set(audit):
        raise VEMError("V_ctrl and V_audit overlap")
    return ctrl, audit


def mark_update(m_pre, x_u, y_u, marker_pos, y_tilde, t_ft, local_cfg, seed, device,
                batch_size=64):
    """V13: fine-tune a copy of M_pre on D_u with the markers relabelled to y~.

    x_u, y_u: the leaver's training tensors in manifest order (true labels). Plain mean
    cross-entropy, the frozen local optimizer (fresh), batches of `batch_size`, last partial
    batch kept, t_ft passes, each pass in a seeded order (own N1 stream). Returns (state,
    stats); m_pre is never modified."""
    y = y_u.clone()
    pos = torch.as_tensor(list(marker_pos), dtype=torch.long, device=y.device)
    y[pos] = int(y_tilde)
    model = build_model(seed=0)
    model.load_state_dict(m_pre, strict=True)
    model.to(device)
    model.train()
    opt = make_local_optimizer(model, local_cfg)
    n = len(y)
    steps, loss_sum = 0, 0.0
    for p in range(int(t_ft)):
        g = torch.Generator().manual_seed(n1_derive_seed(int(seed), "n1_vem_mark_order", p))
        perm = torch.randperm(n, generator=g).to(x_u.device)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_u[b]), y[b], reduction="mean")
            loss.backward()
            opt.step()
            steps += 1
            loss_sum += float(loss.detach()) * len(b)
    if not math.isfinite(loss_sum):
        raise FloatingPointError("non-finite marking loss")
    state = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    return state, {"steps": steps, "passes": int(t_ft), "mean_loss": loss_sum / (n * t_ft)}


def marked_aggregate(uploads, weights, leaver, marked_state):
    """V4: the marked update replaces the leaver's ordinary upload; plain FedAvg otherwise."""
    if str(leaver) not in uploads:
        raise VEMError("leaver upload missing")
    ups = OrderedDict((c, (marked_state if c == str(leaver) else s)) for c, s in uploads.items())
    return fedavg_aggregate(ups, dict(weights))


# --- checking ----------------------------------------------------------------------------------------
@torch.no_grad()
def marker_losses(state, x_m, y_tilde, device, bs=2000):
    """VS3: per-marker cross-entropy toward y~, eval mode, no augmentation, float64."""
    m = mcgr._model(state, device, False)
    yt = torch.full((len(x_m),), int(y_tilde), dtype=torch.long, device=x_m.device)
    out, acc = [], []
    for i in range(0, len(x_m), bs):
        o = m(x_m[i:i + bs]).double()
        out.append(F.cross_entropy(o, yt[i:i + bs], reduction="none"))
        acc.append((o.argmax(1) == yt[i:i + bs]).double())
    return torch.cat(out).cpu(), float(torch.cat(acc).mean()) if out else float("nan")


def _kth(sorted_vals, q, upper=False):
    B = len(sorted_vals)
    k = int(math.ceil((1.0 - q) * B)) if upper else int(math.ceil(q * B))
    k = min(max(k, 1), B)
    return float(sorted_vals[k - 1])


def evidence(l_pre, l_0, l_c, level, n_boot, gen):
    """VS4 + VS10. Point V^on = mean(l_c - l_0) / mean(l_pre - l_0); bootstrap bounds."""
    l_pre, l_0, l_c = (torch.as_tensor(v, dtype=torch.float64) for v in (l_pre, l_0, l_c))
    m = len(l_0)
    if m == 0:
        raise VEMError("empty marker set")
    D = float((l_pre - l_0).mean())
    R = float((l_c - l_0).mean())
    V = R / D if D > 0 else float("nan")
    idx = torch.randint(0, m, (n_boot, m), generator=gen)
    Db = (l_pre - l_0)[idx].mean(1)
    Rb = (l_c - l_0)[idx].mean(1)
    ok = Db > 0
    Vb = torch.where(ok, Rb / torch.where(ok, Db, torch.ones_like(Db)), torch.zeros_like(Db))
    lo = torch.sort(torch.where(ok, Vb, torch.full_like(Vb, -math.inf))).values
    hi = torch.sort(torch.where(ok, Vb, torch.full_like(Vb, math.inf))).values
    return {"V_on": V, "L": _kth(lo, level), "U": _kth(hi, level, upper=True), "D": D, "R": R,
            "m": m, "degenerate": int((~ok).sum())}


def depth_lower_bound(l_pre, l_0, level, n_boot, gen):
    """M9: bootstrap lower bound of the mean depth at the given level."""
    d = torch.as_tensor(l_pre, dtype=torch.float64) - torch.as_tensor(l_0, dtype=torch.float64)
    idx = torch.randint(0, len(d), (n_boot, len(d)), generator=gen)
    return _kth(torch.sort(d[idx].mean(1)).values, level)


def marking_checks(sel, ctrl, audit, lc_pre, lc_0, la_pre, la_0, cfg, gen):
    """M1-M9 with the structural-first policy (vem.yaml marking_policy)."""
    codes = list(sel["codes"])
    flags = []
    if not ctrl and "EMPTY_CONTROL_SET" not in codes:
        codes.append("EMPTY_CONTROL_SET")
    if not audit:
        flags.append("AUDIT_EMPTY")
    vals = [v for v in (lc_pre, lc_0, la_pre, la_0) if v is not None and len(v)]
    if any(not bool(torch.isfinite(torch.as_tensor(v)).all()) for v in vals):
        codes.append("NONFINITE_REFERENCE_LOSS")
    out = {"structural_ok": not any(c in STRUCTURAL for c in codes), "flags": flags,
           "m_ctrl": len(ctrl), "m_audit": len(audit), "depth_mean": None, "depth_lb": None}
    if out["structural_ok"]:
        D = float((torch.as_tensor(lc_pre) - torch.as_tensor(lc_0)).double().mean())
        lb = depth_lower_bound(lc_pre, lc_0, cfg.level, cfg.n_boot, gen)
        out.update(depth_mean=D, depth_lb=lb)
        if len(ctrl) < cfg.m_min:
            codes.append("TOO_FEW_CONTROL_MARKERS")
        if not (cfg.delta_mark > 0 and D >= cfg.delta_mark):
            codes.append("SHALLOW_MARKING")
        if not lb > 0:
            codes.append("DEPTH_NOT_SIGNIFICANT")
    out["codes"] = codes
    out["ok"] = not codes
    return out


# --- leaver-side Gamma with markers excluded (the N1 membership-gap verifier, not VeriFi) -----------
def leaver_data_without(dataset, manifest, seed, device, exclude_idx):
    """mcgr.LeaverData with the markers removed from D_u (their training labels were changed)."""
    L = mcgr.LeaverData(dataset, manifest, seed, device, True)
    train = np.asarray(manifest["clients"][str(manifest["leaver"]["client_id"])]["train"])
    keep = torch.as_tensor(~np.isin(train, np.asarray(list(exclude_idx), dtype=np.int64)),
                           device=L.yD.device)
    L.xD, L.yD = L.xD[keep], L.yD[keep]
    L.wD = mcgr.member_weights(L.yD, torch.cat([L.yVd, L.yVc]), True)
    return L


# --- offline label (frozen N1 definition, markers excluded from ACC_u as in VS15) -----------------
def label_row(ev_x, ev_a, ev_b, ev_c, guard=-0.02):
    """|g| <= b2 and U_val, U_test >= -0.02 vs Retrain* (A100); g and b2 on D_u \\ markers."""
    acc = lambda e, k: float(e[k]["acc"])                       # noqa: E731
    a = acc(ev_a, "u_train_nm")
    b2 = max(abs(acc(ev_b, "u_train_nm") - a), abs(acc(ev_c, "u_train_nm") - a))
    g = acc(ev_x, "u_train_nm") - a
    u_val = acc(ev_x, "r_val") - acc(ev_a, "r_val")
    u_test = acc(ev_x, "test") - acc(ev_a, "test")
    return {"g": g, "b2": b2, "U_val": u_val, "U_test": u_test,
            "R": bool(abs(g) <= b2 and u_val >= guard and u_test >= guard),
            "g_full_Du": acc(ev_x, "u_train") - acc(ev_a, "u_train")}


# --- MODIFIED VeriFi (N1 amendment; NOT the original algorithm) --------------------------------------
def select_markers_modified(losses, preds, probs, labels, train_idx, kappa_pct):
    """As select_markers (same pool and markers, V8-V11), but y~ = the most predicted label
    among predictions that differ from the markers' true class; if no marker is mispredicted,
    the non-true class with the largest summed softmax probability. Ties: smallest index.
    `probs`: (n, C) softmax outputs of M_pre aligned with `losses`."""
    out = select_markers(losses, preds, labels, train_idx, kappa_pct)
    out["codes"] = [c for c in out["codes"] if c != "LABEL_NOT_ERRONEOUS"]
    if not out["markers"]:
        return out
    mk = np.asarray(out["markers"])
    p = np.asarray(preds)[mk]
    wrong = p[p != out["cls"]]
    if len(wrong):
        out["y_tilde"], out["rule"] = _argmax_count(wrong), "most_predicted_incorrect"
    else:
        s = np.asarray(probs, dtype=np.float64)[mk].sum(0)
        s[out["cls"]] = -np.inf
        out["y_tilde"], out["rule"] = int(np.argmax(s)), "max_prob_incorrect"
    if out["y_tilde"] == out["cls"]:
        raise VEMError("modified rule produced the true class")
    return out
