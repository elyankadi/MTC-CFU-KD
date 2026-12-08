"""Sample-weighted FedAvg aggregation (F2; config federation section, D11).

    theta_{t+1} = sum_i n_i * theta_i^{t+1} / sum_i n_i,   n_i = client i's num_train

Rules, all fixed by configs/fedavg.json:
  * aggregation  "fedavg_num_train_weighted": weights are the clients' training-set sizes
    from the manifest (validation examples never count);
  * aggregation_dtype "float64": every parameter is accumulated in float64 and cast back
    to its own dtype once, at the end;
  * client_order "ascending_id": clients are summed in increasing integer id, whatever
    the order of the input mapping, so the floating-point result never depends on it.
The inputs are never modified and the output shares no storage with them. The model has
no buffers (GroupNorm, D5), so every state_dict entry is a floating-point parameter;
anything else is refused rather than averaged.
"""

from collections import OrderedDict

import torch


def _ordered_ids(ids):
    try:
        return sorted(ids, key=int)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"client ids must be integer strings, got {sorted(map(str, ids))}") from exc


def client_weights(manifest, client_ids=None):
    """{client_id: num_train} from the manifest, in ascending id order.

    Default: all clients (pretraining uses every client, including the future leaver).
    """
    ids = manifest["clients"].keys() if client_ids is None else [str(c) for c in client_ids]
    weights = OrderedDict()
    for cid in _ordered_ids(ids):
        if cid not in manifest["clients"]:
            raise KeyError(f"Unknown client: {cid}")
        weights[cid] = int(manifest["clients"][cid]["num_train"])
    return weights


def fedavg_aggregate(states, weights):
    """Weighted average of client state_dicts.

    states:  {client_id: state_dict}  (same keys, order, shapes, dtypes and device)
    weights: {client_id: int > 0}     (the clients' num_train; same ids as `states`)
    Returns a new state_dict with the key order of the lowest-id client's state_dict.
    """
    if not states:
        raise ValueError("no client states to aggregate")
    if set(states) != set(weights):
        raise ValueError(f"state ids {sorted(states)} != weight ids {sorted(weights)}")
    ids = _ordered_ids(states)
    for cid in ids:
        w = weights[cid]
        if isinstance(w, bool) or not isinstance(w, int) or w <= 0:
            raise ValueError(f"weight of client {cid} must be a positive int, got {w!r}")
    total = sum(weights[cid] for cid in ids)

    reference = states[ids[0]]
    keys = list(reference.keys())
    for cid in ids:
        if list(states[cid].keys()) != keys:
            raise ValueError(f"client {cid} has different state_dict keys or key order")
        for key in keys:
            t, r = states[cid][key], reference[key]
            if not torch.is_tensor(t) or not t.is_floating_point():
                raise ValueError(f"{key} of client {cid} is not a floating-point tensor")
            if t.shape != r.shape or t.dtype != r.dtype or t.device != r.device:
                raise ValueError(f"{key} of client {cid} differs in shape, dtype or device")

    result = OrderedDict()
    with torch.no_grad():
        for key in keys:
            acc = torch.zeros(reference[key].shape, dtype=torch.float64,
                              device=reference[key].device)
            for cid in ids:
                # n_i is an exact integer in float64, and so is each product's scale.
                acc.add_(states[cid][key].detach().to(torch.float64), alpha=weights[cid])
            result[key] = (acc / total).to(reference[key].dtype)
    return result
