"""MTC-DC: distribution-corrected MTC-CFU with optional class-conditional forget quotas.

Development module (branch n1-mtc-dc). It does NOT modify the frozen MTC-CFU (`n1/mtc_cfu.py`,
commit 00fe0b8); it reuses its confidence history, scores, counterfactual targets, leaver step and
undiluted aggregation unchanged, and adds:

  (1) the distribution-corrected forget-set size k_DC (doc 11), with explicit edge-case rules;
  (2) class-conditional quotas: the per-class terms of k_DC allocate the forget budget across
      classes, and the confidence history ranks examples *within* each class;
  (3) correctness fixes for degenerate plans (empty forget set, empty preservation set).

Notation (leaver u, class c): n_uc / n_vc = class-c counts in D_u / V_u; N_c = federation-wide
class-c count (secure aggregation); s_c = n_uc / N_c; aD_c, aV_c = M0 accuracy on class c of
D_u / V_u; pooled aD, aV.  Learning-curve correction with exponent b (frozen b = 1/2):
    Delta_c = min{aV_c, (1 - aV_c)[(1 - s_c)^(-b) - 1]}   (Delta_c = aV_c if s_c >= 1)
    Delta   = sum_c (n_uc / n_u) Delta_c
    k_DC    = clip(round(n_u (aD - aV + Delta)), 0, |C|).
Class terms:  k_c = n_uc (aD_c - aV_c + Delta_c),  the class-c share of the expected flip count.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np

from n1 import mtc_cfu as mtc

NUM_CLASSES = 10


@dataclass(frozen=True)
class DCConfig:
    b: float = 0.5                 # learning-curve exponent (frozen from DC_DEV_SPEC)
    allocation: str = "global"     # "global" | "quota" | "quota_eb" | "quota_sg"
    poor_m0_guard: bool = True     # aD - aV <= 0  ->  Delta := 0 (doc 11 sec. 5)
    skip_empty: bool = True        # k == 0  ->  no leaver step (correctness fix)

    def as_dict(self):
        return asdict(self)


# --- estimation -------------------------------------------------------------------------------------
def delta_c(a, s, b=0.5):
    """Learning-curve correction for one class (edge rules of doc 11 sec. 5)."""
    if s >= 1.0:
        return float(a)
    if s <= 0.0:
        return 0.0
    return float(min(a, (1.0 - a) * ((1.0 - s) ** (-b) - 1.0)))


def class_estimates(y_u, correct_u, y_v, correct_v, N_c, b=0.5, poor_m0_guard=True):
    """All leaver-side quantities. Inputs are numpy arrays (labels, M0-correctness) and N_c."""
    y_u = np.asarray(y_u); correct_u = np.asarray(correct_u, bool)
    y_v = np.asarray(y_v); correct_v = np.asarray(correct_v, bool)
    N_c = np.asarray(N_c, float)
    n_u = len(y_u)
    nuc = np.bincount(y_u, minlength=NUM_CLASSES).astype(float)
    nvc = np.bincount(y_v, minlength=NUM_CLASSES).astype(float) if len(y_v) else np.zeros(NUM_CLASSES)
    cap = np.bincount(y_u[correct_u], minlength=NUM_CLASSES).astype(int)
    n_correct = int(correct_u.sum())
    if n_u == 0:
        raise mtc.MTCError("empty leaver dataset")
    aD = float(correct_u.mean())
    status = []
    if len(y_v) == 0:
        status.append("empty_V: no held-out evidence, k = 0")
        z = np.zeros(NUM_CLASSES)
        return {"k_frozen": 0, "k_DC": 0, "k_DC_raw": float("nan"), "Delta": 0.0, "aD": aD, "aV": float("nan"),
                "kc_raw": z, "kc_eb": z, "var_k": np.full(NUM_CLASSES, np.inf), "cap": cap, "n_correct": n_correct, "status": status, "per_class_table": {}}
    aV = float(correct_v.mean())
    gap = aD - aV
    if gap <= 0:
        status.append(f"non_positive_gap ({gap:+.4f})")
    per, Dl, kc_raw, var_c, gap_c = {}, 0.0, np.zeros(NUM_CLASSES), np.full(NUM_CLASSES, np.inf), np.zeros(NUM_CLASSES)
    var_k = np.full(NUM_CLASSES, np.inf)
    for c in range(NUM_CLASSES):
        if nuc[c] == 0:
            continue
        aDc = float(correct_u[y_u == c].mean())
        if nvc[c] > 0:
            aVc = float(correct_v[y_v == c].mean())
            # Laplace (rule-of-succession) smoothing only for the sampling-variance estimate
            p = (correct_v[y_v == c].sum() + 1.0) / (nvc[c] + 2.0)
            var_c[c] = p * (1.0 - p) / nvc[c]
        else:
            aVc = aV
            status.append(f"class {c} absent from V_u: pooled aV used")
        s = nuc[c] / N_c[c] if N_c[c] > 0 else 1.0
        if s >= 1.0:
            status.append(f"class {c}: leaver holds all federation examples (s_c = 1)")
        dc = delta_c(aVc, s, b)
        if poor_m0_guard and gap <= 0:
            dc = 0.0
            slope = -1.0
        elif s >= 1.0 or (s > 0 and dc == aVc and aVc < (1.0 - aVc) * ((1.0 - s) ** (-b) - 1.0)):
            slope = 0.0                                   # Delta_c = aV_c: gap_c = aD_c, no V noise
        else:
            slope = -1.0 - (((1.0 - s) ** (-b) - 1.0) if s > 0 else 0.0)   # d gap_c / d aV_c (delta method)
        if np.isfinite(var_c[c]):
            var_k[c] = max((nuc[c] * slope) ** 2 * var_c[c], 1e-12)
        Dl += nuc[c] / n_u * dc
        gap_c[c] = aDc - aVc + dc
        kc_raw[c] = nuc[c] * gap_c[c]
        per[c] = {"n_uc": int(nuc[c]), "n_vc": int(nvc[c]), "s_c": float(s), "aD_c": aDc, "aV_c": aVc,
                  "Delta_c": dc, "k_c": float(kc_raw[c]), "cap_c": int(cap[c])}
    if poor_m0_guard and gap <= 0:
        status.append("poor-M0 guard: Delta := 0")
    k_frozen, _ = mtc.k_hat(aD, aV, n_u, n_correct)
    raw = n_u * (gap + Dl)
    k_dc = int(min(max(round(raw), 0), n_correct))
    kc_eb = eb_shrink(gap_c, var_c, nuc) * nuc
    for c in per:
        per[c]["k_c_eb"] = float(kc_eb[c])
    return {"k_frozen": k_frozen, "k_DC": k_dc, "k_DC_raw": raw, "Delta": Dl, "aD": aD, "aV": aV,
            "kc_raw": kc_raw, "kc_eb": kc_eb, "var_k": var_k, "cap": cap, "n_correct": n_correct, "status": status,
            "per_class_table": per}


def eb_shrink(gap_c, var_c, nuc):
    """Normal-normal empirical-Bayes shrinkage of per-class gaps (DerSimonian-Laird tau^2).

    gap_c ~ N(theta_c, var_c), theta_c ~ N(mu, tau^2); posterior mean
    mu + tau^2/(tau^2 + var_c) (gap_c - mu). Classes without V_u evidence (var = inf) get mu.
    No tuning parameter: mu and tau^2 are method-of-moments estimates from the classes present.
    """
    present = nuc > 0
    fin = present & np.isfinite(var_c) & (var_c > 0)
    out = np.zeros(NUM_CLASSES)
    if fin.sum() == 0:
        return out
    w = 1.0 / var_c[fin]; g = gap_c[fin]
    mu = float((w * g).sum() / w.sum())
    m = int(fin.sum())
    if m >= 2:
        Q = float((w * (g - mu) ** 2).sum())
        denom = float(w.sum() - (w ** 2).sum() / w.sum())
        tau2 = max(0.0, (Q - (m - 1)) / denom) if denom > 0 else 0.0
    else:
        tau2 = 0.0
    for c in np.flatnonzero(present):
        if fin[c]:
            B = tau2 / (tau2 + var_c[c]) if (tau2 + var_c[c]) > 0 else 0.0
            out[c] = mu + B * (gap_c[c] - mu)
        else:
            out[c] = mu
    return out


def shrink_toward_prior(kc_raw, var_k, prior):
    """Empirical-Bayes shrinkage of the per-class estimates towards an informative prior allocation.

    d_c = kc_raw_c - prior_c ~ N(delta_c, v_c),  delta_c ~ N(0, tau^2)  (prior mean 0: the prior allocation
    is unbiased on average); tau^2 by the method of moments for a known mean,
    tau^2 = max(0, (sum_c w_c d_c^2 - m) / sum_c w_c), w_c = 1/v_c;  posterior mean
    prior_c + tau^2/(tau^2 + v_c) d_c. Classes without evidence (v = inf) keep the prior. No tuning parameter.
    """
    kc_raw = np.asarray(kc_raw, float); prior = np.asarray(prior, float); var_k = np.asarray(var_k, float)
    d = kc_raw - prior
    fin = np.isfinite(var_k) & (var_k > 0)
    out = prior.copy()
    if fin.sum() == 0:
        return out, 0.0
    w = 1.0 / var_k[fin]
    tau2 = max(0.0, float((w * d[fin] ** 2).sum() - fin.sum()) / float(w.sum()))
    B = np.zeros_like(d)
    B[fin] = tau2 / (tau2 + var_k[fin])
    return prior + B * d, tau2


# --- allocation and selection ---------------------------------------------------------------------
def quotas(kc, k, cap):
    """Integer quotas q_c >= 0, q_c <= cap_c, sum q_c = min(k, sum cap), proportional to max(kc, 0).

    Capped proportional allocation (water-filling) + largest-remainder rounding; ties -> lower class.
    If no class has a positive term, the budget is spread proportionally to cap (equivalent to no
    class information). Deterministic.
    """
    cap = np.asarray(cap, int); kc = np.maximum(np.asarray(kc, float), 0.0)
    k = int(min(k, cap.sum()))
    q = np.zeros(NUM_CLASSES, int)
    if k <= 0:
        return q
    w = np.where(cap > 0, kc, 0.0)
    if w.sum() <= 0:
        w = cap.astype(float)
    x = np.zeros(NUM_CLASSES)
    free = cap > 0
    remaining = float(k)
    for _ in range(NUM_CLASSES + 1):           # water-filling: at most one class saturates per pass
        if remaining <= 1e-12 or not free.any() or w[free].sum() <= 0:
            break
        share = remaining * w / w[free].sum() * free
        over = free & (x + share > cap)
        if not over.any():
            x = x + share; remaining = 0.0; break
        remaining -= float((cap[over] - x[over]).sum()); x[over] = cap[over]; free = free & ~over
    if remaining > 1e-9 and free.any():          # weights exhausted: fill by capacity
        room = (cap - x) * free
        x = x + remaining * room / room.sum()
    q = np.floor(x + 1e-9).astype(int)
    q = np.minimum(q, cap)
    short = k - q.sum()
    frac = x - q
    for c in sorted(range(NUM_CLASSES), key=lambda c: (-frac[c], c)):
        if short <= 0:
            break
        if q[c] < cap[c]:
            q[c] += 1; short -= 1
    assert q.sum() == k and (q <= cap).all() and (q >= 0).all()
    return q


def sg_quotas(scores, correct, y, est, k):
    """Score-guided EB quotas: shrink the per-class estimates k_c towards the allocation implied by global
    top-k ranking (the prior), with the delta-method sampling variance of k_c; then apportion k."""
    prior = np.bincount(np.asarray(y)[select_global(scores, correct, k)], minlength=NUM_CLASSES).astype(float)
    tot = est["kc_raw"].clip(min=0).sum()
    kc = est["kc_raw"] * (k / tot) if tot > 0 else est["kc_raw"]      # same total as the prior
    post, _ = shrink_toward_prior(kc, est["var_k"] * (k / tot) ** 2 if tot > 0 else est["var_k"], prior)
    return quotas(post, k, est["cap"])


def select_global(scores, correct, k):
    return mtc.select(scores, correct, k)


def select_quota(scores, correct, y, q):
    """Within each class c: the q_c correct members with the largest score (stable; lower index)."""
    scores = np.asarray(scores, float); correct = np.asarray(correct, bool); y = np.asarray(y)
    picks = []
    for c in range(NUM_CLASSES):
        if q[c] <= 0:
            continue
        cand = np.flatnonzero(correct & (y == c))
        order = cand[np.argsort(-scores[cand], kind="stable")]
        picks.append(order[:q[c]])
    return np.sort(np.concatenate(picks)).astype(np.int64) if picks else np.zeros(0, np.int64)


# --- plan -----------------------------------------------------------------------------------------
def plan(m0, x_u, y_u, x_v, y_v, history_mean, N_c, mtc_cfg, dc_cfg):
    """Frozen MTC plan with k := k_DC and the configured allocation. Leaver-local inputs + N_c."""
    base = mtc.plan(m0, x_u, y_u, x_v, y_v, history_mean, mtc_cfg)
    logits = mtc.m0_predictions(m0, x_u, y_u).cpu()
    y = y_u.cpu().numpy(); correct = (logits.argmax(1).numpy() == y)
    if len(y_v):
        cv = (mtc.m0_predictions(m0, x_v, y_v).cpu().argmax(1).numpy() == y_v.cpu().numpy())
    else:
        cv = np.zeros(0, bool)
    est = class_estimates(y, correct, y_v.cpu().numpy(), cv, N_c, dc_cfg.b, dc_cfg.poor_m0_guard)
    assert est["k_frozen"] == base["k_hat"] or not math.isfinite(base["acc_V"])
    k = est["k_DC"]
    if dc_cfg.allocation == "global":
        S = select_global(base["scores"], correct, k); q = np.bincount(y[S], minlength=NUM_CLASSES)
    elif dc_cfg.allocation in ("quota", "quota_eb"):
        kc = est["kc_raw"] if dc_cfg.allocation == "quota" else est["kc_eb"]
        q = quotas(kc, k, est["cap"]); S = select_quota(base["scores"], correct, y, q)
    elif dc_cfg.allocation == "quota_sg":
        q = sg_quotas(base["scores"], correct, y, est, k); S = select_quota(base["scores"], correct, y, q)
    else:
        raise mtc.MTCError(f"unknown allocation {dc_cfg.allocation!r}")
    keep = np.setdiff1d(np.arange(len(y)), S)
    status = list(est["status"])
    if len(S) == 0:
        status.append("empty_forget_set: leaver step skipped; NOT evidence of unlearning")
    if len(keep) == 0:
        status.append("empty_preservation_set: preservation term dropped")
    return dict(base, S=S, keep=keep, k_hat=int(len(S)), k_raw=est["k_DC_raw"], quotas=np.asarray(q).tolist(),
                k_frozen=est["k_frozen"], k_DC=k, Delta=est["Delta"], per_class=est["per_class_table"],
                status=status, skip_leaver=bool(dc_cfg.skip_empty and len(S) == 0))


def unlearning_round(uploads, weights, leaver, m0_state, x_u, y_u, pl, mtc_cfg, seed, device, p_u):
    """Leaver step + undiluted aggregation; with an empty forget set the leaver step is skipped and the
    round is a retained-only FedAvg round from M0 (the leaver contributes nothing). Returns (theta_1, log)."""
    from src.fedavg import fedavg_aggregate
    if pl.get("skip_leaver"):
        ups = {c: s for c, s in uploads.items() if c != str(leaver)}
        w = {c: v for c, v in weights.items() if c != str(leaver)}
        return fedavg_aggregate(ups, w), {"skipped": True, "steps": 0}
    th_u, log = mtc.leaver_step(m0_state, x_u, y_u, pl, mtc_cfg, seed, device)
    log["skipped"] = False
    return mtc.aggregate(uploads, weights, leaver, th_u, m0_state, p_u, mtc_cfg.undiluted), log
