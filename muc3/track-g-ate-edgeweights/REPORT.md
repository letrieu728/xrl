# Track G — ATE LunarLander + edge weights CartPole (Mục 3, CausalXRL)

Run: 2026-11-23 ~13:37–14:02 UTC (20:37–21:02 +07). CPU-only, $0, no Modal.
All output under `~/workspace/xrl-muc3-fixes/track-g-ate-edgeweights/`.
Nothing was written into the report, deck, project page, repo, or Drive.
No original Mục 3 file was modified (repo `git status` clean, HEAD `ae9096e`).

## 0. What "ATE" means here — read this first

The paper does **not** define a global-graph edge rule based on the pooled
ATE. Paper Algorithm 1 (lines 11–14) computes **CATE samples**
τ = f(κ̃_j(1)) − f(κ̃_j(0)) and confirms an edge "if the ranked majority
of CATE samples are either larger or smaller than zero". The repo's
default pipeline `infer_DBN(method='ate')` calls `infer_causes_hte`
(HTE clustering) — verified in `infer_network.py`: `method == 'ate'`
→ `infer_causes_hte(...)`. So the repo's default "ate" is HTE, **not**
paper Algorithm 1 and **not** a pooled ATE.

This track computes the repo's **true** ATE (`bart.ATE` → R `ate`):
per-draw ATE = rowMeans(ITE draws over estimation points), ATE = mean
over 500 draws, 95% CI = quantiles (2.5%/97.5%) over per-draw ATEs,
edge iff the CI excludes 0. The ATE edge set below is a
**supplementary/diagnostic analysis** — it is NOT paper Algorithm 1
and must NOT replace the stored 44-edge (LunarLander) / 13-edge
(CartPole) HTE graphs.

## 1. ATE LunarLander — DONE

Two computations of the same estimand, different fits/splits:

| Computation | Split / fit | Edges 90% / 95% / 99% |
|---|---|---|
| (a) From saved group-4 draws (no refit) | HTE refit, 70/30, split seed 0, X_est n=2215 | **51 / 47 / 36** |
| (b) Fresh repo-faithful (`infer_causes_ate` logic) | 50/50 split, per-target seed 1000+i, 12 targets, 22,2 min | **46 / 40 / 34** |

**Validation (the key check):** the draws-recompute method was validated
against the repo's own `bart.ATE` on LunarLander itself, inside the fresh
run (same fitted model + same X_est per column): **144/144 pairs checked,
max |ΔATE| = 2,7e-15, max |ΔCI| = 4,5e-14, 0 mismatches at 95%.**
The recompute math is exact; (a) vs (b) differences are refit/split
noise, not method error.

**Edge-set comparisons at 95%:**

| Comparison | Shared | Only first | Only second | Jaccard |
|---|---|---|---|---|
| Fresh ATE (40) vs draws ATE (47) | 32 | 8 | 15 | 0,582 |
| Fresh ATE (40) vs stored HTE (44) | 31 | 9 | 13 | 0,585 |
| Fresh ATE (40) vs refit HTE (39) | 29 | 11 | 10 | 0,580 |
| Draws ATE (47) vs stored HTE (44) | 32 | 15 | 12 | 0,542 |

**Reading:** ATE and HTE disagree moderately (Jaccard ~0,54–0,59) because
they ask different questions. ATE misses HTE edges whose effects cancel
on average (sign-flipping across clusters — e.g. 7 refit-HTE edges and
13 stored-HTE edges are not ATE-significant) and finds edges HTE misses
(small consistent average effects significant when pooled, but no single
cluster's CI excludes 0). Example: group 4's weakest stable HTE edge
`vx→x` (mean |ITE| 0,0047) is **not** ATE-significant (ATE +0,0027,
CI95 [−0,0010, +0,0050]) — its signed mean effect is small; the HTE
significance came from a cluster, not the average.

**Per-target fresh-ATE causes (95%):** x: [x, vx]; y: [y]; vx: [x, vx,
angle]; vy: [x, y, vy, left_contact]; angle: [angle, angular_velocity,
left_contact]; angular_velocity: [angular_velocity, left_contact,
right_contact]; left_contact: [y, left_contact, right_contact];
right_contact: [y, left_contact, right_contact]; do_nothing:
[left_contact, right_contact, do_nothing, fire_left_engine];
fire_left_engine: [vx, angle, angular_velocity, fire_left_engine];
fire_main_engine: [y, vx, vy, angular_velocity, left_contact,
right_contact]; fire_right_engine: [vx, angle, angular_velocity,
fire_right_engine].

## 2. CartPole edge weights — DONE (was blocked: no draws existed)

Fresh refit on the stored replay (200 ep / 6,115 transitions, sha256
`da5e73d1…`, 70/30 split, per-target seed 1000+i, 2,6 min), ITE draws
saved (5 files, 176 MB). Refit HTE edges **15 / 12 / 10** at 90/95/99%;
refit ATE edges **20 / 19 / 17**. Phase-2 recompute from saved draws:
**0/75 mismatches** (HTE + ATE decisions + weights).

**Ranked 95% edges (mean |ITE|, same definition as group 4's LL weights):**

| # | Edge | mean \|ITE\| | Survives 99%? | margin95 |
|---|---|---|---|---|
| 1 | pole_angle → push | 3,1595 | yes | 3,729 |
| 2 | cart_position → push | 1,8537 | yes | 2,421 |
| 3 | push → push | 1,0756 | yes | 0,6915 |
| 4 | pole_velocity → pole_velocity | 1,0359 | yes | 1,0063 |
| 5 | cart_velocity → cart_velocity | 0,8513 | yes | 0,7521 |
| 6 | pole_velocity → push | 0,6907 | **no (fragile)** | 0,0365 |
| 7 | push → pole_velocity | 0,5872 | yes | 0,5581 |
| 8 | push → cart_velocity | 0,4163 | yes | 0,3872 |
| 9 | pole_angle → pole_angle | 0,1009 | yes | 0,0913 |
| 10 | cart_position → cart_position | 0,0753 | yes | 0,0726 |
| 11 | pole_velocity → pole_angle | 0,0259 | **no (fragile)** | 0,0103 |
| 12 | cart_velocity → cart_position | 0,0186 | yes | 0,0073 |

**Fragile (95% edges lost at 99%): 2** — `pole_velocity → push`
(0,6907) and `pole_velocity → pole_angle` (0,0259). **Neither is a
stored edge** (both are refit-only gains).

**Stored-edge mapping (13 stored edges): 10/13 are in the refit's
stable set, 0 stored edges are fragile, 3 stored edges are absent
from the refit** — `cart_velocity → pole_angle`,
`pole_angle → cart_position`, `pole_angle → pole_velocity` (refit
noise, not fragility; 1 of the 3, `pole_angle → cart_position`, does
appear in the refit's ATE95 set). Refit HTE95 (12) vs stored (13):
Jaccard **0,667** (only-refit 2, only-stored 3).

**Weakest stable edge: `cart_velocity → cart_position`, mean |ITE|
0,0186** (survives 99%, margin95 0,0073).

## 3. What improved, what fell short

**Improved / achieved:**
- Both remaining gaps are now closed with verified numbers: ATE
  LunarLander was never run before — now run twice (fresh + draws),
  cross-validated to machine precision; CartPole edge weights did not
  exist — now computed with saved draws for future re-analysis.
- The draws-recompute method itself is validated (144/144, ~1e-14),
  so group 4's LL edge weights rest on a verified method.
- No VM restart hit the run (22,2 + 2,6 min BART, uninterrupted).

**Fell short / caveats:**
- ATE and HTE edge sets agree only moderately (Jaccard ~0,54–0,59):
  the LunarLander graph is decision-rule-sensitive; there is no single
  "true" edge count, and the ATE set must not be presented as the
  paper's graph.
- CartPole refit reproduces only 10/13 stored edges — refit noise
  (±1–2 edges, as established before); the 3 missing stored edges are
  not proven absent, just not reproduced in this draw.
- Edge weights are mean |ITE| on standardised inputs — NOT causal
  coefficients with physical units, NOT comparable across targets
  with different outcome scales, and from a single fit (descriptive,
  not population values). Same caveat as group 4's LL weights.
- Diagnostic only: neither result changes any Mục 3 headline number
  (fidelity, stored graphs). Do not merge into report/deck without
  Triệu's decision.

## 4. Files

- `scripts/ate_from_draws.py` — ATE from saved LL draws (pure numpy)
- `scripts/run_lunarlander_ate_fresh.py` — fresh repo ATE (BART)
- `scripts/run_cartpole_refit.py` — CartPole refit + draws + weights
- `scripts/recompute_cartpole_from_draws.py` — CartPole phase-2 check
- `scripts/run_track_g.sh` — sequential resume-safe driver
- `results/ate-lunarlander-draws/ate_lunarlander_from_draws.json`
- `results/ate-lunarlander-fresh/lunarlander_ate_fresh.json` (+ `per_target/`, `ate_comparison.json`)
- `results/cartpole-refit/cartpole_refit.json` (+ `per_target/`, `ite_draws_cartpole/` 5×~35 MB)
- `results/cartpole-edgeweights/edge_weights.json`
- `logs/` — driver + per-step logs
