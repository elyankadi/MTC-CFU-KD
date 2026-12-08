"""CFU local contrastive unlearning: the leaving client's update (F10.1).

Paper: Jiang et al., IEEE TMC, DOI 10.1109/TMC.2026.3725778, Sec. IV-C, Eqs. 7-9 and
Alg. 1 lines 7-14. Plan items C4-C16. Development configuration: configs/cfu_dev.json.

For one unlearning sample x of the leaver u (client-level unlearning, L_ce = 0):

    z_u = f(x; theta_u)      anchor: the leaver's working model; the only gradient path
    z_p = f(x; omega_ran)    positive reference, randomly initialised, frozen
    z_n = f(x; omega_pre)    negative reference, the pretrained model M0, frozen

    L_con(x) = -log[ exp(s_p/tau) / (exp(s_n/tau) + exp(s_p/tau)) ]
             = softplus(-(s_p - s_n)/tau)            (exact rewrite, numerically stable)
    s_p = cos(z_u, z_p),  s_n = cos(z_u, z_n)
    L_u = mu * mean over the batch of L_con          (E1; mu = 1, plan C12)

f is CNN3.features (z = ReLU(projection(encoder(x))), 256-d). Three models are kept
apart and never assumed equal:
  omega_pre     the pretrained reference M0 (plan C5), fixed for every round;
  global_state  the global model at the start of the round, omega_g^(t-1), from which the
                leaver's working copy starts (Alg. 1 line 7). It equals omega_pre only in
                round t = 1; this is measured (`start_equals_omega_pre`), never assumed;
  omega_ran     a CNN3 initialised from seed stream "omega_ran" (plan C6, D8), fixed per run.

Labels are never used: batches arrive as (images, labels) from the accepted loader and
the labels are discarded before any computation (paper Sec. IV-C, plan C13).

Head behaviour (analytical, conditional): L_u has no path to the classifier head, so
the head's gradient stays None (gradients are cleared with set_to_none=True), and
torch.optim.SGD skips every parameter whose gradient is None, including its weight-decay
term. The head therefore stays bit-identical as long as (1) the loss is mu * L_con with
L_ce = 0, (2) the optimizer skips parameters without a gradient (SGD does), and (3) no
other code touches the head. `leaver_pass` always reports the head delta. `leaver_update`
raises HeadChangedError when the configuration satisfies conditions (1)-(2), which every
configuration valid in F10 does, and the head changed anyway.

Nothing here trains more than one local pass, aggregates, calibrates, evaluates,
writes files or loads checkpoints.
"""

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.cfu_config import check_manifest_allowed, validate_cfu_config, value
from src.checkpoint import weights_sha256
from src.data import leaver_id, make_client_loader
from src.model import CNN3, build_model
from src.seeding import derive_seed

COSINE_EPS = 1e-8            # E2: s(a, b) = a.b / (max(|a|, eps) * max(|b|, eps))
REDUCTION = "mean"           # E1: batch mean of the per-sample loss
LEAVER_LOSS = "mu_times_lcon_lce_zero"


class ReferenceModelError(RuntimeError):
    """A reference model is not frozen or its weights changed."""


class StartStateError(RuntimeError):
    """The starting global state is not the one the caller declared."""


class HeadChangedError(RuntimeError):
    """The classifier head changed although the configuration implies it cannot."""


# --- loss ------------------------------------------------------------------------------
def cosine(a, b, eps=COSINE_EPS):
    """Row-wise cosine similarity a.b / (max(|a|, eps) * max(|b|, eps)).

    max(|a|, eps) is computed as sqrt(max(|a|^2, eps^2)), which is the same number but
    has a finite gradient at a = 0 (sqrt of an exact zero would give NaN).
    """
    if a.dim() != 2 or a.shape != b.shape:
        raise ValueError(f"cosine needs two [batch, dim] tensors of equal shape, got "
                         f"{tuple(a.shape)} and {tuple(b.shape)}")
    eps2 = float(eps) ** 2
    na = torch.sqrt(torch.clamp_min((a * a).sum(dim=1), eps2))
    nb = torch.sqrt(torch.clamp_min((b * b).sum(dim=1), eps2))
    return (a * b).sum(dim=1) / (na * nb)


def similarity_terms(z_u, z_p, z_n, eps=COSINE_EPS):
    """(s_p, s_n, g) per sample, with g = s_p - s_n."""
    s_p = cosine(z_u, z_p, eps)
    s_n = cosine(z_u, z_n, eps)
    return s_p, s_n, s_p - s_n


def per_sample_lcon(z_u, z_p, z_n, tau, eps=COSINE_EPS):
    """Eq. 7 per sample, as softplus(-g/tau). z_p and z_n must carry no gradient."""
    if z_p.requires_grad or z_n.requires_grad:
        raise ValueError("reference features must not require gradients")
    if not (isinstance(tau, float) and tau > 0.0):
        raise ValueError(f"tau must be a positive float, got {tau!r}")
    _, _, g = similarity_terms(z_u, z_p, z_n, eps)
    return F.softplus(-g / tau)


def contrastive_loss(z_u, z_p, z_n, tau, mu=1.0, eps=COSINE_EPS):
    """L_u = mu * mean over the batch of L_con (Eqs. 7 and 9, client-level)."""
    return mu * per_sample_lcon(z_u, z_p, z_n, tau, eps).mean()


# --- reference models ------------------------------------------------------------------------
def freeze(model):
    """No gradients, inference mode. Returns the same model."""
    model.requires_grad_(False)
    model.eval()
    return model


def build_omega_ran(seed):
    """omega_ran: CNN3 with PyTorch's default initialisation under stream 'omega_ran'.

    Distinct from theta_init (stream 'init'). The global RNG is left untouched. Frozen.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(int(seed), "omega_ran"))
        model = CNN3(num_classes=10, feature_dim=256)
    return freeze(model)


def _model_from_state(state, device):
    model = build_model(seed=0)          # values overwritten; seed keeps the global RNG untouched
    model.load_state_dict(state, strict=True)
    return model.to(device)


@dataclass
class References:
    omega_pre: torch.nn.Module
    omega_ran: torch.nn.Module
    omega_pre_sha256: str
    omega_ran_sha256: str
    omega_pre_identity: str          # e.g. "<run_id>/checkpoints/round_0012.pt"
    omega_ran_seed: int


def make_references(omega_pre_state, omega_pre_identity, omega_ran_seed, device="cpu"):
    """Frozen omega_pre (from a state dict) and omega_ran (from a seed), with their hashes."""
    pre = freeze(_model_from_state(omega_pre_state, device))
    ran = freeze(build_omega_ran(omega_ran_seed).to(device))
    return References(omega_pre=pre, omega_ran=ran,
                      omega_pre_sha256=weights_sha256(pre.state_dict()),
                      omega_ran_sha256=weights_sha256(ran.state_dict()),
                      omega_pre_identity=str(omega_pre_identity),
                      omega_ran_seed=int(omega_ran_seed))


def check_references(refs):
    """Raise ReferenceModelError unless both references are frozen and unchanged."""
    for name, model, expected in (("omega_pre", refs.omega_pre, refs.omega_pre_sha256),
                                  ("omega_ran", refs.omega_ran, refs.omega_ran_sha256)):
        if any(p.requires_grad for p in model.parameters()):
            raise ReferenceModelError(f"{name} has parameters that require gradients")
        if any(p.grad is not None for p in model.parameters()):
            raise ReferenceModelError(f"{name} has accumulated gradients")
        if model.training:
            raise ReferenceModelError(f"{name} is not in eval mode")
        got = weights_sha256(model.state_dict())
        if got != expected:
            raise ReferenceModelError(f"{name} weights changed: {got} != {expected}")


# --- low-level pass ------------------------------------------------------------------------------
def _l2_delta(before, after):
    total = 0.0
    for b, a in zip(before, after):
        total += float(((a.detach().to(torch.float64) - b.to(torch.float64)) ** 2).sum())
    return math.sqrt(total)


def leaver_pass(model, refs, batches, tau, mu, optimizer, device="cpu", eps=COSINE_EPS):
    """One pass of contrastive unlearning over `batches` (iterable of (images, labels)).

    Labels are discarded. Updates `model` in place with `optimizer`. Reports, and never
    enforces, the head and extractor deltas. Raises FloatingPointError on a non-finite
    loss or parameter.
    """
    head_before = [p.detach().clone() for p in model.head_parameters()]
    ext_before = [p.detach().clone() for p in model.extractor_parameters()]
    model.train()
    sum_lcon = torch.zeros((), dtype=torch.float64, device=device)
    num_examples = num_batches = 0
    dead = torch.zeros((), dtype=torch.int64, device=device)
    first = last = None
    for images, _labels in batches:                    # labels are never used
        images = images.to(device, non_blocking=True)
        with torch.no_grad():
            z_p = refs.omega_ran.features(images)
            z_n = refs.omega_pre.features(images)
        optimizer.zero_grad(set_to_none=True)
        z_u = model.features(images)
        per = per_sample_lcon(z_u, z_p, z_n, tau, eps)
        loss = mu * per.mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            s_p, s_n, g = similarity_terms(z_u.detach(), z_p, z_n, eps)
            means = torch.stack([s_p.mean(), s_n.mean(), g.mean(), per.detach().mean()])
            if first is None:
                first = means.clone()
            last = means
            sum_lcon += per.detach().to(torch.float64).sum()
            dead += (z_u.detach().abs().sum(dim=1) == 0).sum()
        num_examples += int(images.shape[0])
        num_batches += 1
    if num_batches == 0:
        raise ValueError("no batches")
    total = float(sum_lcon.item())
    if not math.isfinite(total):
        raise FloatingPointError("non-finite contrastive loss in the leaver pass")
    for p in model.parameters():
        if not bool(torch.isfinite(p).all()):
            raise FloatingPointError("non-finite parameter after the leaver pass")
    head_after = [p.detach() for p in model.head_parameters()]
    ext_after = [p.detach() for p in model.extractor_parameters()]
    first, last = first.tolist(), last.tolist()
    return {
        "num_examples": num_examples, "num_batches": num_batches,
        "sum_lcon": total, "mean_lcon": total / num_examples,
        "first_batch": {"s_p": first[0], "s_n": first[1], "g": first[2], "lcon": first[3]},
        "last_batch": {"s_p": last[0], "s_n": last[1], "g": last[2], "lcon": last[3]},
        "dead_anchors": int(dead.item()),
        "head_unchanged": all(torch.equal(b, a) for b, a in zip(head_before, head_after)),
        "head_delta_l2": _l2_delta(head_before, head_after),
        "extractor_delta_l2": _l2_delta(ext_before, ext_after),
    }


# --- config-driven update -------------------------------------------------------------------------
def make_leaver_optimizer(model, cfg):
    """Fresh plain SGD over all parameters (E4), values from the CFU config."""
    return torch.optim.SGD(model.parameters(), lr=value(cfg, "leaver.lr"),
                           momentum=value(cfg, "leaver.momentum"),
                           dampening=value(cfg, "leaver.dampening"),
                           nesterov=value(cfg, "leaver.nesterov"),
                           weight_decay=value(cfg, "leaver.weight_decay"))


def head_invariant_expected(cfg):
    """True when the configuration satisfies the head-unchanged conditions.

    (1) the leaver's loss has no path to the head (mu * L_con, L_ce = 0);
    (2) the optimizer is torch.optim.SGD, which skips parameters whose gradient is None
        (weight decay included), and leaver_pass clears gradients with set_to_none=True.
    Every configuration that src.cfu_config accepts in F10 satisfies both.
    """
    return (value(cfg, "leaver.loss") == LEAVER_LOSS
            and value(cfg, "leaver.optimizer") == "sgd")


def leaver_update(global_state, refs, dataset, manifest, round_idx, cfu_cfg, device="cpu",
                  expected_start_sha256=None):
    """The leaving client's local update for one unlearning round (Alg. 1 lines 7-14).

    global_state  omega_g^(t-1), the global model at the start of the round (not modified)
    refs          References (omega_pre, omega_ran), checked before and after
    round_idx     global round index T_l + t (D8.1 batch order); supplied by the caller
    Returns (state, stats). The caller runs src.env.configure_determinism() first.
    """
    validate_cfu_config(cfu_cfg)
    seed_set = check_manifest_allowed(cfu_cfg, manifest)     # gate before any data access
    if value(cfu_cfg, "data.path") != "loader":
        raise ValueError("only the DataLoader path is supported")
    check_references(refs)

    start_sha256 = weights_sha256(global_state)
    if expected_start_sha256 is not None and start_sha256 != expected_start_sha256:
        raise StartStateError(f"starting global state {start_sha256} != declared "
                              f"{expected_start_sha256}")

    leaver = str(leaver_id(manifest))
    expected_n = int(manifest["clients"][leaver]["num_train"])
    batch_size = value(cfu_cfg, "leaver.batch_size")
    tau = value(cfu_cfg, "contrastive.tau")
    mu = value(cfu_cfg, "contrastive.mu")

    model = _model_from_state(global_state, device)
    optimizer = make_leaver_optimizer(model, cfu_cfg)
    loader = make_client_loader(dataset, manifest, leaver, "train", batch_size=batch_size,
                                round_idx=round_idx, device=device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    stats = leaver_pass(model, refs, loader, tau, mu, optimizer, device=device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start

    if stats["num_examples"] != expected_n:
        raise RuntimeError(f"leaver {leaver}: {stats['num_examples']} examples, manifest "
                           f"says {expected_n}")
    if stats["num_batches"] != math.ceil(expected_n / batch_size):
        raise RuntimeError(f"leaver {leaver}: {stats['num_batches']} batches, expected "
                           f"{math.ceil(expected_n / batch_size)}")
    check_references(refs)

    enforce = head_invariant_expected(cfu_cfg)
    if enforce and not stats["head_unchanged"]:
        raise HeadChangedError(f"classifier head changed (|delta| = {stats['head_delta_l2']}) "
                               "under a configuration where it cannot; refusing the update")

    state = type(model.state_dict())(
        (k, v.detach().clone()) for k, v in model.state_dict().items())
    stats.update({
        "client_id": leaver, "round": int(round_idx), "seed_set": seed_set,
        "start_sha256": start_sha256, "end_sha256": weights_sha256(state),
        "omega_pre_sha256": refs.omega_pre_sha256, "omega_pre_identity": refs.omega_pre_identity,
        "omega_ran_sha256": refs.omega_ran_sha256, "omega_ran_seed": refs.omega_ran_seed,
        "start_equals_omega_pre": start_sha256 == refs.omega_pre_sha256,
        "head_invariant_enforced": enforce, "seconds": seconds,
    })
    return state, stats
