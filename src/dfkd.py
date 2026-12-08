"""CFU knowledge generators: data-free distillation from uploaded heads (F10.2).

Paper: Jiang et al., IEEE TMC, DOI 10.1109/TMC.2026.3725778, Sec. III-C (Eqs. 4-6) and
Sec. IV-C (Eq. 10, Alg. 1 line 23). Plan items C19-C23. Development configuration only.

In unlearning round t the server distils two generators:
  G_u from W_u = {the leaver's uploaded model}       (group 0)
  G_r from W_r = {the 9 retained uploaded models}    (group 1)
Each generator maps (eps, y) to a 256-d representation z and is trained so that the
UNWEIGHTED MEAN OF THE GROUP'S HEAD LOGITS classifies z as y (Eq. 5; U5):
    y ~ Uniform{0..9} (C21),  eps ~ N(0, I),  z = G(eps | y)
    L_gen = mean_b CE( (1/N_g) sum_i h_i(z_b), y_b )
Teachers are only the heads (Linear 256 -> 10) of the uploads, frozen (Eq. 6). No data,
no client label counts and no marker information are used.

PROVISIONAL, development only (U3-U5; NOT stated in the paper): the architecture
[eps(64) || onehot(10)] -> Linear(74, 256) -> ReLU -> Linear(256, 256) -> ReLU, Adam with
betas (0.9, 0.999), eps 1e-8, 200 steps, batch 128, fresh initialisation every round and
the mean-of-logits ensemble. The paper states only "a lightweight two-layer MLP", the
FedGen-style framework of its ref. [32] and eta_g = 0.001.

Randomness: every draw comes from a CPU torch.Generator seeded with
derive_seed(seed, "generator", t, group, purpose) (G2), so it is identical on CPU and
CUDA and never touches the global CPU or CUDA RNG. Initialisation runs on CPU under
torch.random.fork_rng(devices=[]) and seeds ONLY torch.default_generator (the CPU
generator): torch.manual_seed would also reseed every CUDA generator, which
fork_rng(devices=[]) does not restore (F10.2 fix 2). The "generator" purpose is
domain-separated from every FedAvg and F10.1 stream ("init", "batch_order", "omega_ran").

  group  0 = G_u, 1 = G_r, 2 = shared
  purpose 0 = initialisation, 1 = distillation draws, 2 = Eq. 11 prior draws (shared),
          3 = reserved for F10.3 calibration draws (shared), 4 = diagnostic draws

Fail-closed: the seed gate runs before anything else; at every optimizer step the loss
and every gradient are checked before the update; teacher heads are hashed before and
after; the trained generator is frozen and hashed. Generators are never checkpointed.
"""

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cfu_config import (check_seed_allowed, cfu_config_sha256, validate_cfu_config,
                            value)
from src.checkpoint import weights_sha256
from src.seeding import derive_seed

NUM_CLASSES = 10
FEATURE_DIM = 256
GROUP_U, GROUP_R, GROUP_SHARED = 0, 1, 2
PURPOSE_INIT, PURPOSE_DISTILL, PURPOSE_PRIOR, PURPOSE_CALIBRATION, PURPOSE_DIAGNOSTIC = (
    0, 1, 2, 3, 4)
DIAGNOSTIC_SAMPLES = 1024         # G7: teacher-accuracy diagnostic, measurement only
LOSS_WINDOW = 20
SUPPORTED_ARCHITECTURE = "concat_noise_onehot__linear_relu__linear_relu"


class GeneratorError(RuntimeError):
    """A generator is not frozen, changed, or cannot be built from this configuration."""


class TeacherError(RuntimeError):
    """A teacher head is malformed, non-finite, trainable or changed."""


# --- seed streams -------------------------------------------------------------------------
def stream_seed(seed, t, group, purpose):
    for name, v in (("seed", seed), ("t", t), ("group", group), ("purpose", purpose)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"{name} must be an int, got {v!r}")
    if t < 1:
        raise ValueError(f"t is the unlearning round (>= 1), got {t}")
    if group not in (GROUP_U, GROUP_R, GROUP_SHARED):
        raise ValueError(f"unknown group {group}")
    if purpose not in (PURPOSE_INIT, PURPOSE_DISTILL, PURPOSE_PRIOR, PURPOSE_CALIBRATION,
                       PURPOSE_DIAGNOSTIC):
        raise ValueError(f"unknown purpose {purpose}")
    return derive_seed(seed, "generator", t, group, purpose)


def cpu_generator(seed, t, group, purpose):
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(seed, t, group, purpose))
    return g


# --- generator ----------------------------------------------------------------------------------
class Generator(nn.Module):
    """[eps || onehot(y)] -> Linear -> ReLU -> Linear -> (ReLU). Provisional (U3)."""

    def __init__(self, noise_dim, hidden_dim, out_dim=FEATURE_DIM, num_classes=NUM_CLASSES,
                 output_activation="relu"):
        super().__init__()
        if output_activation not in ("relu", "none"):
            raise ValueError(f"output_activation {output_activation!r}")
        self.noise_dim, self.num_classes = int(noise_dim), int(num_classes)
        self.output_activation = output_activation
        self.fc1 = nn.Linear(self.noise_dim + self.num_classes, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(out_dim))

    def forward(self, eps, y):
        if eps.dim() != 2 or eps.shape[1] != self.noise_dim or y.shape != (eps.shape[0],):
            raise ValueError(f"bad generator input shapes {tuple(eps.shape)}, {tuple(y.shape)}")
        onehot = F.one_hot(y, self.num_classes).to(eps.dtype)
        z = self.fc2(torch.relu(self.fc1(torch.cat([eps, onehot], dim=1))))
        return torch.relu(z) if self.output_activation == "relu" else z


def _check_generator_config(cfg):
    validate_cfu_config(cfg)
    if value(cfg, "generator.architecture") != SUPPORTED_ARCHITECTURE:
        raise GeneratorError("unsupported generator architecture")
    if value(cfg, "generator.init") != "fresh_each_round":
        raise GeneratorError("only fresh_each_round initialisation is implemented (U4)")
    if value(cfg, "generator.label_prior") != "uniform":
        raise GeneratorError("only the uniform label prior is implemented (C21)")
    if value(cfg, "generator.noise_distribution") != "standard_normal":
        raise GeneratorError("only standard-normal noise is implemented (Eq. 4)")


def build_generator(cfg, seed, t, group):
    """Fresh generator on CPU from stream (t, group, 0); the global RNG is untouched."""
    _check_generator_config(cfg)
    if group not in (GROUP_U, GROUP_R):
        raise ValueError("generators are built for group 0 (G_u) or 1 (G_r)")
    with torch.random.fork_rng(devices=[]):
        # CPU generator only. torch.manual_seed() would also reseed all CUDA generators,
        # and fork_rng(devices=[]) restores only the CPU state (F10.2 fix 2). The CPU
        # seeding, and therefore every initial weight, is identical to torch.manual_seed.
        torch.default_generator.manual_seed(stream_seed(seed, t, group, PURPOSE_INIT))
        return Generator(value(cfg, "generator.noise_dim"), value(cfg, "generator.hidden_dim"),
                         FEATURE_DIM, NUM_CLASSES, value(cfg, "generator.output_activation"))


def make_generator_optimizer(gen, cfg):
    lr = value(cfg, "generator.lr")
    wd = value(cfg, "generator.weight_decay")
    if value(cfg, "generator.optimizer") == "adam":
        return torch.optim.Adam(gen.parameters(), lr=lr,
                                betas=tuple(value(cfg, "generator.adam_betas")),
                                eps=value(cfg, "generator.adam_eps"), weight_decay=wd,
                                foreach=False)                                    # G9
    return torch.optim.SGD(gen.parameters(), lr=lr, weight_decay=wd, foreach=False)


def freeze(module):
    """Frozen = no stored gradients, no gradient tracking, inference mode.

    Gradients left by the last optimizer step are released first (set to None); they are
    not part of the model, so the weights and their hash are unchanged (F10.2 fix 1).
    """
    module.zero_grad(set_to_none=True)
    module.requires_grad_(False)
    module.eval()
    return module


# --- teachers ------------------------------------------------------------------------------------------
def head_sha256(weight, bias):
    return weights_sha256(OrderedDict([("head.weight", weight), ("head.bias", bias)]))


@dataclass
class Teachers:
    client_ids: tuple            # ascending client id (G6)
    weight: torch.Tensor         # [N, 10, 256], frozen
    bias: torch.Tensor           # [N, 10], frozen
    head_sha256: dict            # client id -> head hash


def teachers_from_states(states, device="cpu"):
    """Frozen, stacked heads of uploaded state dicts {client_id: state}, ascending id."""
    if not states:
        raise TeacherError("no teacher states")
    ids = sorted((str(c) for c in states), key=int)
    if len(set(ids)) != len(ids):
        raise TeacherError("duplicate client ids")
    by_id = {str(c): s for c, s in states.items()}
    weights, biases, hashes = [], [], {}
    for cid in ids:
        st = by_id[cid]
        w, b = st["head.weight"], st["head.bias"]
        if tuple(w.shape) != (NUM_CLASSES, FEATURE_DIM) or tuple(b.shape) != (NUM_CLASSES,):
            raise TeacherError(f"client {cid}: head shapes {tuple(w.shape)}, {tuple(b.shape)}")
        if w.dtype != torch.float32 or b.dtype != torch.float32:
            raise TeacherError(f"client {cid}: head is not float32")
        if not (bool(torch.isfinite(w).all()) and bool(torch.isfinite(b).all())):
            raise TeacherError(f"client {cid}: non-finite head")
        hashes[cid] = head_sha256(w, b)
        weights.append(w.detach().to(device).clone())
        biases.append(b.detach().to(device).clone())
    t = Teachers(tuple(ids), torch.stack(weights).requires_grad_(False),
                 torch.stack(biases).requires_grad_(False), hashes)
    check_teachers(t)
    return t


def check_teachers(teachers):
    if teachers.weight.requires_grad or teachers.bias.requires_grad:
        raise TeacherError("teacher tensors require gradients")
    if teachers.weight.grad is not None or teachers.bias.grad is not None:
        raise TeacherError("teacher tensors hold gradients")
    for i, cid in enumerate(teachers.client_ids):
        if head_sha256(teachers.weight[i], teachers.bias[i]) != teachers.head_sha256[cid]:
            raise TeacherError(f"teacher head of client {cid} changed")


def ensemble_logits(teachers, z):
    """Unweighted mean over the group of h_i(z) = z W_i^T + b_i (Eq. 5; U5)."""
    per = torch.einsum("bd,nkd->bnk", z, teachers.weight) + teachers.bias.unsqueeze(0)
    return per.mean(dim=1)


# --- distillation ----------------------------------------------------------------------------------------
def _check_step(loss, params, step):
    """Fail before the optimizer step if the loss or any gradient is not finite."""
    flags = [torch.isfinite(loss).all()]
    for p in params:
        if p.grad is None:
            raise FloatingPointError(f"step {step}: a generator parameter has no gradient")
        flags.append(torch.isfinite(p.grad).all())
    if not bool(torch.stack(flags).all()):
        raise FloatingPointError(f"step {step}: non-finite generator loss or gradient; "
                                 "no update applied")


def distill_generator(teachers, cfg, seed, t, group, device="cpu"):
    """Train one fresh generator against `teachers`. Returns (frozen generator, stats)."""
    check_seed_allowed(cfg, seed)                         # gate before any computation
    _check_generator_config(cfg)
    check_teachers(teachers)
    steps = value(cfg, "generator.steps")
    batch = value(cfg, "generator.batch_size")
    nd = value(cfg, "generator.noise_dim")

    gen = build_generator(cfg, seed, t, group).to(device)
    gen.train()
    params = list(gen.parameters())
    opt = make_generator_optimizer(gen, cfg)
    draws = cpu_generator(seed, t, group, PURPOSE_DISTILL)
    hist = torch.zeros(NUM_CLASSES, dtype=torch.int64)
    losses = []
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for step in range(steps):
        y = torch.randint(0, NUM_CLASSES, (batch,), generator=draws)       # C21, G3
        eps = torch.randn(batch, nd, generator=draws)
        hist += torch.bincount(y, minlength=NUM_CLASSES)
        y_d, eps_d = y.to(device), eps.to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(ensemble_logits(teachers, gen(eps_d, y_d)), y_d)
        loss.backward()
        _check_step(loss, params, step)
        opt.step()
        losses.append(float(loss.detach()))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    for p in params:
        if not bool(torch.isfinite(p).all()):
            raise FloatingPointError("non-finite generator parameter after training")
    freeze(gen)
    check_teachers(teachers)

    diag = cpu_generator(seed, t, group, PURPOSE_DIAGNOSTIC)
    y = torch.randint(0, NUM_CLASSES, (DIAGNOSTIC_SAMPLES,), generator=diag)
    eps = torch.randn(DIAGNOSTIC_SAMPLES, nd, generator=diag)
    with torch.no_grad():
        z = gen(eps.to(device), y.to(device))
        pred = ensemble_logits(teachers, z).argmax(dim=1)
        accuracy = float((pred == y.to(device)).to(torch.float64).mean())
        dead = float((z.abs().sum(dim=1) == 0).to(torch.float64).mean())
    w = min(LOSS_WINDOW, len(losses))
    stats = {
        "group": group, "t": t, "steps": steps, "batch_size": batch,
        "loss_first": losses[0], "loss_last": losses[-1],
        "loss_first_window_mean": sum(losses[:w]) / w,
        "loss_last_window_mean": sum(losses[-w:]) / w,
        "teacher_accuracy": accuracy, "dead_output_fraction": dead,
        "label_histogram": [int(v) for v in hist],
        "generator_sha256": weights_sha256(gen.state_dict()),
        "teacher_client_ids": list(teachers.client_ids),
        "teacher_head_sha256": dict(teachers.head_sha256),
        "stream_seeds": {"init": stream_seed(seed, t, group, PURPOSE_INIT),
                         "distill": stream_seed(seed, t, group, PURPOSE_DISTILL),
                         "diagnostic": stream_seed(seed, t, group, PURPOSE_DIAGNOSTIC)},
        "seconds": seconds,
    }
    return gen, stats


@dataclass
class GeneratorPair:
    """What F10.3 receives: the exact trained generators and their identities."""
    G_u: nn.Module
    G_r: nn.Module
    G_u_sha256: str
    G_r_sha256: str
    seed: int
    t: int
    cfu_config_sha256: str
    stats: dict = field(default_factory=dict)

    @classmethod
    def from_modules(cls, G_u, G_r, seed, t, cfu_config_sha256, stats=None):
        freeze(G_u)
        freeze(G_r)
        return cls(G_u, G_r, weights_sha256(G_u.state_dict()), weights_sha256(G_r.state_dict()),
                   int(seed), int(t), str(cfu_config_sha256), dict(stats or {}))


def check_generator_pair(pair):
    """Raise GeneratorError unless both generators are frozen and unchanged."""
    for name, gen, expected in (("G_u", pair.G_u, pair.G_u_sha256),
                                ("G_r", pair.G_r, pair.G_r_sha256)):
        if gen.training:
            raise GeneratorError(f"{name} is not in eval mode")
        if any(p.requires_grad or p.grad is not None for p in gen.parameters()):
            raise GeneratorError(f"{name} is not frozen")
        if weights_sha256(gen.state_dict()) != expected:
            raise GeneratorError(f"{name} changed after training")


def distill_pair(leaver_id, leaver_state, retained_states, cfg, seed, t, device="cpu",
                 previous_global_state=None):
    """Eq. 10: G_u from the leaver's upload, G_r from the retained uploads.

    retained_states: {client_id: uploaded state}; must not contain the leaver and must hold
    num_clients - 1 clients. previous_global_state (optional) is omega_g^(t-1); if given,
    whether the leaver's head equals its head is recorded (measured, never assumed).
    """
    check_seed_allowed(cfg, seed)                         # gate before any computation
    _check_generator_config(cfg)
    leaver_id = str(leaver_id)
    retained_ids = sorted((str(c) for c in retained_states), key=int)
    if leaver_id in retained_ids:
        raise TeacherError("the leaver is also listed as a retained client")
    expected = value(cfg, "federation.num_clients") - 1
    if len(retained_ids) != expected:
        raise TeacherError(f"{len(retained_ids)} retained uploads, expected {expected}")
    teachers_u = teachers_from_states({leaver_id: leaver_state}, device)
    teachers_r = teachers_from_states(retained_states, device)
    G_u, stats_u = distill_generator(teachers_u, cfg, seed, t, GROUP_U, device)
    G_r, stats_r = distill_generator(teachers_r, cfg, seed, t, GROUP_R, device)
    same_head = None
    if previous_global_state is not None:
        same_head = (head_sha256(leaver_state["head.weight"], leaver_state["head.bias"])
                     == head_sha256(previous_global_state["head.weight"],
                                    previous_global_state["head.bias"]))
    stats = {"G_u": stats_u, "G_r": stats_r, "leaver_id": leaver_id,
             "retained_ids": retained_ids,
             "leaver_head_equals_previous_global_head": same_head}
    return GeneratorPair.from_modules(G_u, G_r, seed, t, cfu_config_sha256(cfg), stats)
