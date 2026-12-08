"""Retrain-B manifest view (DR-4' noise floor).

Retrain-B is an independent replica of retraining on the same retained data and recipe:
its theta_init and its D8.1 batch-order stream come from the base seed

    b = derive_seed(seed, "init", 1)

(the same derivation as the R5-P protocol, section 1.2; reimplemented here, the pilot code
is not imported). The view is an in-memory, read-only mapping over a copy of the manifest
with `seed` replaced by b and `manifest_sha256` removed, so it cannot pass for the real
manifest: every accepted manifest validator and seed gate fails closed on it. It is used
only with the accepted src.retrain.retrain_round, after the RC-1 gate and the accepted
retraining gate have admitted the *source* manifest's seed.
"""

from collections.abc import Mapping
from types import MappingProxyType

from src.seeding import derive_seed

VIEW_PART = 1


def _freeze(obj):
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze(v) for v in obj)
    return obj


class OrderSeedView(Mapping):
    __slots__ = ("_data",)

    def __init__(self, manifest, part=VIEW_PART):
        if not isinstance(manifest, dict) or "manifest_sha256" not in manifest:
            raise ValueError("OrderSeedView needs a validated source manifest dict")
        src_seed = int(manifest["seed"])
        b = derive_seed(src_seed, "init", int(part))
        data = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        data["seed"] = b
        data["rc1_view"] = {"kind": "order_seed_view",
                            "source_manifest_sha256": manifest["manifest_sha256"],
                            "source_seed": src_seed, "base_seed": b,
                            "derivation": f"derive_seed({src_seed}, 'init', {int(part)})"}
        object.__setattr__(self, "_data", _freeze(data))

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __setattr__(self, name, value):
        raise AttributeError("OrderSeedView is read-only")

    def __reduce_ex__(self, protocol):
        raise TypeError("OrderSeedView must never be serialized or copied")

    def __copy__(self):
        raise TypeError("OrderSeedView must never be serialized or copied")

    def __deepcopy__(self, memo):
        raise TypeError("OrderSeedView must never be serialized or copied")

    @property
    def base_seed(self):
        return self._data["seed"]

    @property
    def provenance(self):
        return dict(self._data["rc1_view"])
