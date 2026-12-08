"""Seed whitelist for the VeriFi vEM feasibility pilot (n1/VEM_PILOT_SPEC.md).

Admits exactly four Stage 2 seeds, re-used as DEVELOPMENT data for verifier feasibility only
(never confirmation): 401, 402 (alpha 0.5), 421 (alpha 0.1), 426 (alpha 1.0). Their locked
Stage 2 inputs (M0_r99, M0, L100, Retrain*/B/C) are read, never written. Everything else is
refused, in particular 431-440 (untouched) and 441-460 / 201-210 (locked).
Same `role` interface as the other registries, so rc1.registry.accepted_gate_view is reused.
"""

from rc1.registry import GateRefused

ROLE = "n1_vem_pilot_development"
SEEDS = {401: 0.5, 402: 0.5, 421: 0.1, 426: 1.0}
NEVER = set(range(431, 461)) | set(range(201, 211)) | set(range(406, 411))


class VEMPilotRegistry:
    def role(self, seed):
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise GateRefused(f"seed must be an int, got {seed!r}")
        if seed in NEVER:
            raise GateRefused(f"seed {seed} is reserved, consumed or locked: refused")
        if seed not in SEEDS:
            raise GateRefused(f"seed {seed} is not a vEM pilot seed")
        return ROLE

    def alpha_of(self, seed):
        self.role(seed)
        return SEEDS[seed]

    def seeds(self):
        return list(SEEDS)
