# N2_SPEC — MTC-CFU-KD (frozen specification, v1)

- **Status:** FROZEN at the commit recorded in `n2/FREEZE.json` (tag `n2-freeze-v1`).
- **Change policy:** any later change is a new exploratory version requiring new independent confirmation.
- **Lineage:** this specification extends the frozen N1 algorithm MTC-CFU (`n1/mtc_cfu.py`, unchanged). It was selected in N2 development (folder 38, docs 08–10); the selection of the budget T = 3 was made **after** inspecting development results (doc 10, D-N17).

## 1. Name and configurations

| Name | Configuration | Role |
|---|---|---|
| **MTC-CFU-KD (KD-3R)** | one departing-client round + **2** retained-only recovery rounds (T = 3) | **primary** |
| KD-1R | one departing-client round, no recovery (T = 1) | secondary (ultra-efficient) |
| KD-AS | recovery stopped by AS(0.05) (doc 09 rule; cap T = 21) | development comparator (the doc 09 rule's selection) |
| N1 = MTC-CFU | frozen, T = 21 (20 recovery rounds) | comparator |

Development arm names: PKD_DMP (KD with k_mix); N1 = R1.

## 2. Setting, notation and information access

- **Federation:**
  - K = 10 clients, client k holds D_k with n_k = |D_k| and n = Σ n_k.
  - FedAvg with full participation trains M0 = θ_{T_l}, with T_l = 100.
  - Client u requests removal. Its weight is p_u = n_u/n, and R is the set of retained clients.
- **Held-out splits:** every client keeps a 10% stratified held-out split. V_u (the leaver's) is never trained on.
- **Information available to the algorithm:**
  - u's own data D_u and V_u;
  - the global models u received (for the confidence history);
  - M0;
  - federation-wide class counts N_c, obtained once through secure aggregation of class histograms (an assumption inherited from N1's k_DC);
  - the retained clients' ordinary local updates;
  - p_u, which the server knows from FedAvg weights.
- **Never used by the algorithm:** retraining models, test data, other clients' examples, evaluation sets, membership labels.
  - In the confirmatory runner, retraining references are computed **after** every algorithm arm.
  - Retraining references are used only by the evaluator.
- **Forgetting gap** (evaluation only): g(θ) = acc(θ; D_u) − acc(A; D_u), where A is exact retraining without u.

## 3. Algorithm

### 3.1 Pre-request bookkeeping (every client, during ordinary FedAvg)

At 𝒯 = {5, 10, …, 100}, every client k accumulates

  H_k[i] += p_{θ_t}(y_i | x_i)  (i ∈ D_k);  h_i = H_k[i]/|𝒯|;  s_i = 1 − h_i.   (1)

### 3.2 Departing-client round (global round T_l + 1)

1. **Correct set.** C = {i ∈ D_u : argmax f_{M0}(x_i) = y_i}.
2. **Forget-set size** (damped estimator):
   - k̂ = clip(round(n_u·[acc(M0; D_u) − acc(M0; V_u)]), 0, |C|)   (2)
   - k_DC = clip(round(n_u·[acc(M0;D_u) − acc(M0;V_u) + Δ]), 0, |C|), with
     - Δ = Σ_c (n_uc/n_u)·Δ_c,
     - Δ_c = min{aV_c, (1 − aV_c)[(1 − s_c)^{−1/2} − 1]} (Δ_c = aV_c if s_c ≥ 1),
     - s_c = n_uc/N_c,
     - the poor-M0 guard: Δ := 0 if acc(M0;D_u) − acc(M0;V_u) ≤ 0   (3)
   - **k = round((k̂ + k_DC)/2)**   (4)
   - round() is Python's round-half-to-even.
3. **Selection.** S = the k members of C with the largest s_i; ties broken stably toward the lower index.   (5)
4. **Counterfactual targets.** ỹ_i = argmax_{c≠y_i} f_{M0}(x_i)_c for i ∈ S.   (6)
5. **Local objective (KD anchor).** θ_u is obtained by K = 400 steps of SGD from M0:

   L_u(θ) = CE(θ; S, ỹ) + β·E_{x∈D_u∖S} KL(p_{M0}(·|x) ‖ p_θ(·|x)),  β = 1.   (7)

   - SGD: lr 10⁻³, momentum 0.9.
   - Batches: 64 drawn with replacement from S and from D_u∖S each step, both from one CPU generator seeded with the cell seed.
   - A term is dropped if its set is empty.
   - Teacher probabilities p_{M0} are computed once, in float64, on D_u.
6. **Retained clients.** Each runs its ordinary local round from M0, giving Δ_k = LocalSGD_k(M0) − M0.
7. **Undiluted aggregation.**

   θ_1 = FedAvg({θ_k}_{k∈R} ∪ {θ_u}) + (1 − p_u)(θ_u − M0) = M0 + (θ_u − M0) + Σ_{k∈R}(n_k/n)Δ_k.   (8)

   Client u then deletes its data and leaves.

### 3.3 Recovery (retained clients only)

  θ_{t+1} = Σ_{k∈R} (n_k/n_R)·LocalSGD_k(θ_t),  t = 1, …, T − 1;  output θ_T.   (9)

- KD-3R: T = 3.
- KD-1R: T = 1.
- KD-AS: stop at the first t ≥ 6 with B_t ≥ 0.95·B_{t−3}, cap at 21.
  - B_t = min_{s≤t} L_s;
  - L_t = Σ_{k∈R} Σ_{i∈D_k} CE(f_{θ_t}(x_i), y_i)/n_R, reported by clients before local training.

### 3.4 Pseudocode (KD-3R)

```
Pre-request (every client k, t ∈ {5,10,…,100}): H_k[i] += p_{θ_t}(y_i|x_i)
Leave request of client u:
 1 u: C ← {i : argmax f_M0(x_i) = y_i}
 2 u: k ← round((k̂ + k_DC)/2)                       # Eqs. 2–4 (needs N_c)
 3 u: S ← top-k of C by 1 − H_u[i]/20;  ỹ ← top-2 class of M0 on S
 4 u: p0 ← softmax(f_M0) on D_u∖S;  θ_u ← SGD_400 from M0 on CE(S,ỹ) + KL(p0‖p_θ) on D_u∖S
 5 k∈R: Δ_k ← LocalSGD_k(M0) − M0                      # ordinary local round
 6 server: θ_1 ← M0 + (θ_u − M0) + Σ_{k∈R} (n_k/n)Δ_k;  u deletes its data and leaves
 7 for t = 1, 2: θ_{t+1} ← FedAvg_R(LocalSGD_k(θ_t))
 8 return θ_3
```

## 4. Hyperparameters and models (all inherited unchanged from N1 / N2 development; none tuned on confirmatory data)

| Item | Value |
|---|---|
| Clients; participation; T_l | 10; full; 100 rounds |
| FedAvg local training | SGD lr 0.01, momentum 0.9, 1 epoch, batch 64, no weight decay, no augmentation; float64 aggregation weighted by n_k |
| History logging | t ∈ {5, 10, …, 100} (20 checkpoints) |
| Leaver step | K = 400, SGD lr 10⁻³, momentum 0.9, batch 64 + 64, β = 1 |
| k_DC | b = 1/2, poor-M0 guard, global allocation |
| AS (comparator only) | ε = 0.05, t_min = 6, window 3, cap 21 |
| Models | **CIFAR-10:** CNN3 (3 conv blocks 32/64/128, GroupNorm, projection 2048→256, head 256→10). **CIFAR-100:** CNN3 with a 100-way head. **Fashion-MNIST:** native 1×28×28 two-layer CNN (5×5 convs 32/64, GroupNorm, max-pool, FC 256, head 10). **EMNIST-letters:** the same with a 26-way head |
| Data | CIFAR-10/100 (50k train); FMNIST 60k; EMNIST-letters 124.8k; Dirichlet(α) label skew; 10% held-out split per client; one departing client drawn by a seeded rule |

## 5. Complexity and costs (C_f = one forward pass on one example; C_b = forward + backward)

| Cost | MTC-CFU-KD | N1 |
|---|---|---|
| Pre-request compute, per client | 20·n_k·C_f (≈ 1.2–1.7% of M0 training in development) | same |
| Pre-request storage, per client | 8·n_k bytes | same |
| Leaver compute | n_u·C_f (predictions, teacher) + 400·128·C_b | n_u·C_f + 400·128·C_b |
| Retained compute | (T)·one local epoch per retained client | 21 local epochs |
| Server | O(d) aggregation per round (d = parameters) | same |
| Communication | 2·10 + 2·9·(T − 1) model transfers (T = 3: 56; T = 1: 20) | 380 |
| Total rounds / departing-client rounds | 3 / 1 (KD-1R: 1 / 1) | 21 / 1 |
| Memory | one extra copy of p_{M0} on D_u (n_u × C floats) | – |

## 6. Assumptions and limitations

- The departing client cooperates for one round and holds an unbiased held-out split V_u.
- Class counts N_c are available through secure aggregation.
- Exact retraining is the reference for evaluation. A small |g| is **not** a guarantee of complete unlearning or of privacy.
- Under strong label skew a fixed dose can over-forget.
- The marginal benefit of k_mix over k̂ under KD was **not** measurable in development at T = 3 (median Δ|g| −0.0005). It is retained on a-priori grounds (N1 bias identity; V2 estimator validation) and is tested as a secondary hypothesis.

## 7. Implementation (frozen files)

- `n1/mtc_cfu.py`: N1, unchanged.
- `n1/mtc_dc.py`: k_DC, unchanged.
- `n2/mtc2.py`: KD leaver step and undiluted aggregation.
- `n2/pilot.py`: Run.run_variant and Run.m0_plan.
- `n2/phase3.py`: arm definitions, server signals.
- `n2/confirm.py`: confirmatory runner, with the plan logic for k_mix inlined, identical to `phase3.P3.m0_plan`.
- `n2/adapter.py`: datasets and models.
- `n2/eval2.py`: evaluator.
- The file hashes are recorded in `n2/FREEZE.json`.
