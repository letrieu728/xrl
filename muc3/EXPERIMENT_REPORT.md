# CausalXRL evaluation-only reproduction

## Correction 2026-11-12 (Step 1: baseline comparability; BART not rerun)

The baseline numbers in the Results table below are the **corrected** values.
The CartPole baselines first stored in `results/cartpole/metrics.json`
(LR accuracy 90.76%, DT accuracy 98.20%) measured a **different task** from the
authors' fidelity notebook: state_t -> action_t on all rows, 20% / seed-99
split. They were recomputed under the notebook protocol
([state_t, action_t] -> action_{t+1}, valid steps, 40% / seed-10 split).
Weighted-F1 is reported alongside macro-F1 for the multiclass
environments, because the paper defines F1 as weighted for
multiclass (section 5.2). BART fidelity values are **unchanged** (no BART rerun).
Old numbers are preserved in the original `metrics.json` files and recorded in
the "Superseded numbers" section below. Full detail, including per-class F1,
split counts and replay hashes: [recomputed baselines](./results/baselines_recomputed.md)
(JSON: [baselines_recomputed.json](./results/baselines_recomputed.json)),
script: [recompute_baselines_weighted_f1.py](./scripts/recompute_baselines_weighted_f1.py).

## Follow-up 2026-11-12 (Group 1: recovered metrics, aligned split, graphs)

Three follow-ups landed after the correction above; BART was not refit for
the reported numbers except where stated:

- **LunarLander BART weighted-F1 computed from saved score checkpoints.**
  The per-sample predictions were recovered exactly from the saved
  per-action score checkpoints (re-aggregation reproduces the stored
  accuracy and macro-F1 with difference 0.0), so the BART-vs-Table-1 F1
  comparison is like-for-like. The LunarLander numbers in this report
  are the 200-episode rerun (paper §5.1 budget); see the Results table
  and `lunarlander/BAO-CAO-LUNARLANDER-200EP.md`.
- **CartPole baselines aligned to the BART test split.** The BART run used
  a stratified split while the notebook protocol is unstratified; on the
  shared BART test rows LR is 90.43% / 90.22% and DT 95.42% / 95.32%
  (accuracy / binary F1). See [below](#cartpole-baselines-aligned-to-the-bart-test-split-2026-11-12)
  and `results/baselines_aligned.json` / `baselines_aligned.md`. The
  notebook-split numbers in the Results table remain the primary
  notebook-protocol comparison; the two splits must not be mixed.
- **Global causal graphs plotted and a Fig. 4-style local case study.**
  Plots of the learned graphs for all three environments and one examined
  CartPole state are in the
  [Global causal graphs](#global-causal-graphs-bart-hte-plotted-from-the-learned-cause-lists)
  and [Local case study](#local-case-study-cartpole-fig-4-style) sections
  below. The PNG files live on Drive (same relative paths as the repo)
  because the GitHub connector accepts text files only; the plotting
  scripts are committed in `scripts/`.

## Note 2026-11-16 (GES runs removed)

Note 2026-11-16: the GES structure-learning runs of 2026-11-12 (group 3a) were removed from the repo together with the old extension direction; the results remain in git history. The PC/FCI wall-clock timings in `metrics.json` are untouched replication baselines.

## Note 2026-12-01 (MicroRTS follow-up)

MicroRTS was outside this report's original scope (see "Scope and
conditions" below), but it was later run end-to-end. The 200-episode run
(2026-11-23, paper §5.1 budget) collected 10,001 transitions and learned
a 24-edge graph (action cause `[action]`); the notebook-protocol
fidelity valid set stayed empty (0/5,832 construction A, 0/6,562
construction B), so fidelity is not measurable per the author's
protocol and is skipped. The collection was then extended to the
author's own 500-episode protocol (confirmed by email 2026-11-30;
checkpoint `agent-3.pt` verified byte-identical to the author's copy,
SHA-256 `ad21e903…60db`): 25,158 transitions, a 22-edge graph (Jaccard
0.353 vs the 200-episode graph; action cause `[timestep]`), dedup
removed 0 rows, and the valid set is still empty (0/14,866 A, 0/16,665
B) — structural, not a sample-size effect. Details:
`microrts/results/BAO-CAO-MICRORTS-200EP.md` and
`microrts/results/BAO-CAO-MICRORTS-500EP.md`.

## Scope and conditions

- No RL agent was trained. CartPole uses the repository's hand-written linear policy; LunarLander uses its hand-written PD controller; PongDuel uses the repository's strong/weak heuristic joint policy.
- Seed: 99. CartPole: 200 episodes / 6,115 non-terminal transitions. LunarLander: 200 episodes / 50,141 transitions (paper §5.1 budget; the first run followed the evaluation notebook's smaller episode count and was superseded by this rerun). PongDuel: 200 episodes / 74,445 transitions.
- BART runs use `dbarts` through `rpy2`, four posterior chains and one thread. DBN targets were evaluated in isolated Python/R processes so each completed target is independently checkpointed.
- MicroRTS was intentionally excluded: its old TensorFlow/Torch/gym-microrts stack, missing `stratvis`, and unavailable data are outside this evaluation scope.

## Fidelity protocol (authors' notebooks, yanmluk/causal-xrl @ ae9096e)

- Valid steps: timesteps whose local causal model has more than one non-action cause of the action node (`count > 1`; `eval_fidelity_Cart Pole.ipynb` cell 11, `eval_fidelity_Lunar Lander.ipynb` cell 11). The saved BART runs kept every candidate row (CartPole 6,114/6,114; LunarLander 50,140/50,140), so the recomputed baselines use all t -> t+1 pairs; per-step valid masks were not saved, and reproducing them would require rerunning the BART/SCM inference.
- Features: the full representation row at t, including the action at t. Target: the action at t+1.
- Split: `test_size=0.4, random_state=10`; LunarLander stratified, CartPole unstratified (notebook cell 15 in each). PongDuel has no fidelity notebook, only an inference example; its fidelity valid set is empty under the notebook rule (see Results), so PongDuel fidelity is not measurable per the author's protocol and is skipped.
- Models: `DecisionTreeClassifier(random_state=1)`, `LogisticRegression(random_state=1)` (CartPole: notebook defaults; LunarLander/PongDuel: `max_iter=1000`).
- Metrics: accuracy is the notebook metric. F1 follows the paper (section 5.2: "average='weighted' if multiclass"): binary F1 for CartPole, weighted-F1 for LunarLander/PongDuel. Macro-F1 is kept alongside for the multiclass environments. Note the group's CartPole BART fidelity used a stratified split while the notebook split is unstratified, so BART and recomputed-baseline test rows differ; the full aligned-split baseline comparison (LR 90.43% / 90.22%, DT 95.42% / 95.32%, same test rows as BART) is in `results/baselines_aligned.md` ([JSON](./results/baselines_aligned.json)).

## Results

| Environment | Causal BART fidelity | Logistic Regression | Decision Tree | BART structure time | PC time | FCI time |
| --- | --- | --- | --- | --- | --- | --- |
| CartPole | accuracy 91.62%, binary F1 91.50% | accuracy 89.62%, binary F1 89.26% | accuracy 93.83%, binary F1 93.64% | 242.19 s | 0.076 s | 0.061 s |
| LunarLander | accuracy 83.11%, weighted-F1 82.69%, macro-F1 72.80% | — | — | 11,701.55 s | 6.293 s | 5.085 s |
| PongDuel | not measurable (valid set empty) — skipped* | — | — | 35,531.20 s | 0.997 s | 0.957 s |

`*` PongDuel has no fidelity notebook. Under the notebook validity rule (more than one non-action local cause), its valid set is empty on all 74,444 rows (59,050 rows with 0 non-self local causes, 15,394 with exactly 1, 0 with more than 1; the only locally active column is `agent1_row`, the action node's sole non-self parent in the learned 53-edge graph), so fidelity is not measurable per the author's protocol and is skipped. See `pongduel/BAO-CAO-PONGDUEL.md`. LunarLander LR/DT baselines at the 200-episode scale exist only as collection-run macro-F1 values (`lunarlander/results/lunarlander/metrics.json`: LR accuracy 77.88% / macro-F1 63.99%, DT 82.08% / 70.41%) and were not recomputed under the notebook protocol, so they are not shown above.

Sample counts (t -> t+1 pairs / train / test): CartPole 6,114 / 3,668 / 2,446; LunarLander 50,140 / 30,084 / 20,056; PongDuel 74,444 / 44,666 / 29,778.

### Superseded numbers (kept for history; do not quote as results)

- CartPole baselines in `results/cartpole/metrics.json` (states -> action_t, 20% / seed 99, stratified): LR accuracy 90.76%, F1 90.43%; DT accuracy 98.20%, F1 98.16%. Rerunning that old task on the same replay reproduces these values exactly, confirming the data is unchanged and only the task definition differed. The old DT value (98.20%) in particular must not be compared with the paper's DT accuracy (94.1%): it classified the action taken *at* each state, which the linear policy makes almost deterministic from the state alone.
- Earlier preliminary LunarLander numbers (smaller episode count than the paper's §5.1 budget) and adapted PongDuel baseline numbers were removed from this package on 2026-12-01 under the replication scope (exact reruns of the author's experiments only); they remain in git history. The LunarLander numbers reported here are the 200-episode rerun; PongDuel fidelity is skipped (valid set empty).

## Comparison with the author-reported Table 1

### BART fidelity vs Table 1

| Environment | Author BART accuracy / F1 | This run | Accuracy difference | F1 difference | Interpretation |
| --- | --- | --- | ---: | ---: | --- |
| CartPole | 91.4% / 91.6% | 91.62% / 91.50% (binary F1) | +0.22 pp | -0.10 pp | Close reproduction of fidelity. |
| LunarLander | 88.7% / 86.6% (weighted F1) | 83.11% / 82.69% (weighted-F1, 200 episodes) | -5.59 pp | -3.91 pp | Like-for-like weighted-F1 comparison; cause of the remaining gap undetermined. Macro-F1 72.80% is kept in the Results table. |
| PongDuel | 90.2% / 90.7% | not measurable (valid set empty) — skipped | N/A | N/A | No like-for-like comparison exists under the author's protocol. |

### Baselines vs Table 1 (paper-comparable F1: binary for CartPole, weighted otherwise)

| Environment | LR accuracy / F1 (paper) | LR this run | DT accuracy / F1 (paper) | DT this run |
| --- | --- | --- | --- | --- |
| CartPole | 88.5% / 90.0% | 89.62% / 89.26% (+1.12 pp / -0.74 pp) | 94.1% / 94.6% | 93.83% / 93.64% (-0.27 pp / -0.96 pp) |
| LunarLander | 81.3% / 80.2% | not recomputed at 200-episode scale | 85.1% / 84.7% | not recomputed at 200-episode scale |
| PongDuel | 81.5% / 81.1% | — (fidelity skipped) | 88.3% / 88.4% | — (fidelity skipped) |

As in the paper, Decision Tree beats BART fidelity on CartPole (93.83% vs 91.62% accuracy on the notebook split; 95.42% vs 91.62% on the shared stratified test rows).

### Reasons for the differences

1. **Policies are heuristic, not trained checkpoints.** The repository contains no RL-training code. The rollouts here use the provided linear CartPole policy, PD LunarLander controller and strong/weak PongDuel heuristics. Different state/action distributions directly alter surrogate fidelity and causal tests.
2. **Different sample budgets and split conditions.** LunarLander was rerun at the paper's §5.1 budget of 200 episodes; train/test rows, episode terminations and random split outcomes still need not match the authors' setup. CartPole BART fidelity additionally used a stratified split where the notebook uses an unstratified one (a rerun on the notebook's unstratified split gives 92.86% / 92.70%; see `cartpole/README.md`).
3. **BART runtime configuration differs.** This Windows run uses `dbarts` through `rpy2`, four chains and one thread, with separate Python/R processes per target to prevent native-state failures. The original experiment's in-memory execution, CPU and package versions are unknown.
4. **Metric definition is consequential for multiclass actions.** LunarLander reports macro-F1 across four actions; rare actions lower macro-F1 sharply. BART weighted-F1 (the paper's definition) is 82.69% vs macro-F1 72.80% at the 200-episode scale, so the BART F1 comparison with Table 1 is like-for-like. PongDuel has nine joint actions but no repository fidelity notebook, and its valid set is empty under the notebook rule, so no fidelity number is reported for it.
5. **Timing measurements are not like-for-like.** The author timings appear to measure an in-memory algorithmic path; this run sums isolated BART target processes. PongDuel PC/FCI also require an independent state basis because the raw observation has deterministic duplicate/one-hot columns and Fisher-Z otherwise fails with a singular correlation matrix.

## Recovered metrics and aligned split (2026-11-12)

### LunarLander BART fidelity — weighted F1 from saved score checkpoints

The BART fidelity run stores per-action score checkpoints, and the
aggregate prediction is a deterministic function of them (normalised
score per action, test-set prior where a row has zero total weight,
argmax over the four actions — the logic of
`lunarlander_fidelity_aggregate.py`). Re-aggregating those checkpoints
reproduces the stored accuracy and macro-F1 exactly and gives the
paper's multiclass metric (arXiv:2610.42028v1, §5.2): weighted F1.
At the 200-episode scale reported here: accuracy 83.11%, weighted F1
**82.69%**, macro-F1 72.80% (test n = 20,056). Per-class F1:
do_nothing 87.74% (support 10,272), fire_left_engine 63.43% (1,094),
fire_main_engine 81.93% (7,678), fire_right_engine 58.10% (1,012) —
the gap between weighted F1 and macro-F1 is the rare-action effect.
The group's prior choice (test-set priors, where the author notebook
uses train-set priors) was checked and changes zero predictions, so it
does not affect any reported metric. Numbers:
`lunarlander/results/lunarlander/bart_fidelity_weighted.json`;
recomputation: `scripts/recompute_lunarlander_bart_weighted_f1.py`;
full 200-episode report: `lunarlander/BAO-CAO-LUNARLANDER-200EP.md`.

### CartPole baselines aligned to the BART test split (2026-11-12)

The published CartPole baselines and the BART fidelity numbers were
computed on different test rows. The BART script
(`muc3/scripts/cartpole_bart_fidelity.py`) splits with
`train_test_split(arange(6114), test_size=0.4, random_state=10,
stratify=eval_y)` — stratified — while the author notebook
(`eval_fidelity_Cart Pole.ipynb`, cell 15) splits without stratify,
which is what the primary numbers in `baselines_recomputed.json`
follow. Same sizes (train 3,668 / test 2,446), but only 936 of the
2,446 test rows are shared (Jaccard 0.237). The valid set in both
cases is all 6,114 t -> t+1 candidates: the stored BART run kept
6,114/6,114, so the valid rows are every candidate row (the per-step
mask itself was not saved; the count equality is the evidence).

Recomputed on the BART split exactly (same rows, same
[state_t, action_t] -> action_{t+1} task, notebook model settings):
**logistic regression 90.43% accuracy / 90.22% binary F1; decision
tree 95.42% / 95.32%**. BART on the same rows: 91.62% / 91.50%
(from `bart_fidelity.json`, not recomputed). On the aligned split the
ordering is DT > BART > LR, the same ordering as on the notebook
split (DT 93.83% / LR 89.62%), with different gaps. The aligned
numbers are the like-for-like BART comparison; the unstratified
primary numbers remain the notebook-protocol comparison. The two
splits must not be mixed in one table. Details and test indices:
`muc3/results/baselines_aligned.json` and `baselines_aligned.md`;
script: `muc3/scripts/align_cartpole_baselines_to_bart_split.py`.

## Global causal graphs (BART HTE, plotted from the learned cause lists)

The three figures linked below plot the learned global causal graphs from the
per-target cause lists, one node per variable (state + action) and one
arrow per learned cause relation `cause(t) -> target(t+1)`. The plots
add no information: every arrow is a cause entry from the source files,
and no edge weights are shown because none were stored.

| Environment | Learned cause relations | Drawn arrows | Persistence relations | Source |
| --- | ---: | ---: | ---: | --- |
| CartPole | 13 | 8 | 5 | `results/cartpole/metrics.json` (`bart_targets`) |
| LunarLander | 56 | 44 | 12 | `lunarlander/results/lunarlander/metrics.json` (`bart_targets`, one-hot actions; 200 episodes) |
| PongDuel | 53 | 36 | 17 | `results/pongduel/targets/target_0..20.json` (per-target checkpoints) |

[CartPole global causal graph (PNG, Drive)](https://drive.google.com/file/d/19PicmWOAUWkNyxgcSUc2Hfwpxc7EVCgr/view?usp=drivesdk)

[PongDuel global causal graph (PNG, Drive)](https://drive.google.com/file/d/168rTQwuo08v4uA_Agaqx00UlQQ1X3rsX/view?usp=drivesdk)

(No LunarLander graph PNG is linked: the earlier plot was drawn from the superseded smaller-episode run; the 200-episode cause lists are in `lunarlander/results/lunarlander/metrics.json`.)

Plotting script: [plot_muc3_graphs.py](./scripts/plot_muc3_graphs.py)
(networkx + matplotlib; reruns from the JSON files above).

Two conventions need stating, because they decide what the figures do
and do not show. First, a *persistence* relation — a variable's own
value at `t` learned as a cause of its value at `t+1` (cause == target)
— is not drawn as a self-loop. The node label carries a `(p)` marker
and the figure header prints the persistence count, following the
authors' `DBN_to_causal` collapse
(`cxrl/lib/causal/infer_network.py` @ ae9096e), which drops the
`t -> t+1` self-edge when collapsing the DBN to one layer. The table
above therefore always gives the total alongside the drawn arrows, so
no learned relation is hidden: CartPole 13 = 8 + 5, LunarLander
56 = 44 + 12, PongDuel 53 = 36 + 17. Second, variables with no learned
relation at all are still drawn (grey): in PongDuel, `agent1_col` and
`agent2_col` have no learned cause and no learned effect, and
`dir_NW2` and `encoded_action` are the only variables with learned
causes but no persistence relation.

PongDuel completeness was checked, not assumed: `metrics.json` stores
no per-target causes for PongDuel, so the 21 checkpoint files under
`results/pongduel/targets/` are the source, and their summed
`elapsed_seconds` equal the `bart_hte_isolated_target_sum` in
`metrics.json` exactly (35,531.20 s), confirming the set is complete
(21/21 targets). The same check holds for CartPole (242.19 s) and
LunarLander (11,701.55 s at 200 episodes). The PNG files are stored on Drive under the same relative paths as this report ([CartPole graphs folder](https://drive.google.com/drive/folders/1hld8QccmurkgjnRI5tLzg3-PVe76JIL-), [PongDuel graphs folder](https://drive.google.com/drive/folders/1XbobDlq9cs05NeEgZv4Y33DBTIgf4U8w)), because the GitHub connector accepts text files only. The figures state the environment,
method (BART HTE), episode / transition counts and seed 99 in their
headers: CartPole 200 episodes / 6,115 transitions, PongDuel 200 /
74,445 (LunarLander 200-episode cause lists: 200 / 50,141, in
`lunarlander/results/lunarlander/metrics.json`).

## Local case study (CartPole, Fig. 4 style)

Following the paper's Figure 4 (p. 7) — a sampled game state next to
its local causal model, with signed edge weights — one CartPole state
from the Mục 3 replay was examined with the authors' local-causal
procedure. The local model needs the fitted BART structural causal
models, which Mục 3 did not save (only cause lists), so the five BART
HTE models were refit on the same replay with the same per-target
`infer_causes_hte` call, seeded (seed 99), in 173.8 s with real
`dbarts` 0.9.34 via `rpy2`. The refit reproduces the stored global
causes exactly for `cart_velocity` and `push`, and differs by one
cause on each of the other three targets (`cart_position` loses
`pole_angle`; `pole_angle` trades `cart_velocity` for `pole_velocity`;
`pole_velocity` loses `pole_angle`). The stored lists above remain the
Section 3 global result; the refit exists only to obtain the local
model, and both cause sets are recorded in
[local_case_study.json](./results/cartpole/local_case_study.json).
Script: [local_case_study_cartpole.py](./scripts/local_case_study_cartpole.py).

[CartPole local causal case study figure (PNG, Drive)](https://drive.google.com/file/d/1f3hK-ss1JdSzLjvYTFE9dPT7IObewEyn/view?usp=drivesdk)

The sampled state is replay row 1131 of 6,115, chosen by a fixed rule:
among the 5,086 of 6,114 scanned rows whose local graph has more than
one non-action local cause of `push` (the fidelity notebook's validity
rule), and whose local `push` causes include both inputs of the
hand-written linear policy, the row with the largest `|pole_angle|`.
The state is close to failure: the pole leans right at 0.2075 rad
(11.89°), within 0.002 rad of the 12° termination threshold, while the
cart sits left of centre and moves right.

| Quantity | Value |
| --- | --- |
| `cart_position` / `cart_velocity` | −0.1543 / +0.1748 |
| `pole_angle` / `pole_velocity` | +0.2075 rad (+11.89°) / −0.1255 |
| Policy action at this state | push right (1) |
| Policy score `0.4·(x/2.4) + 0.6·(θ/2.095)` | +0.0337 (position term −0.0257, angle term +0.0594) |
| Recorded next action / next `pole_angle` | 1 / 0.2049 rad |

At this state the local causal model (raw query row, notebook
convention; see the caveat below) has 10 local edges. The local
parents of `push` are `cart_position`, `pole_angle` and `push` itself,
with posterior-mean ITE weights (500 draws; 95% intervals in brackets):

| Local edge into `push` | ITE mean | 95% interval |
| --- | ---: | --- |
| `cart_position -> push` | +2.35 | (+1.54, +3.44) |
| `pole_angle -> push` | +4.16 | (+3.41, +5.00) |
| `push -> push` | +1.51 | (+1.04, +2.02) |

The remaining local edges are `cart_velocity -> cart_position` (+0.02),
`push -> cart_velocity` (+0.39), `push -> pole_velocity` (−0.58), and
local self-effects on all five variables (+0.08, +0.80, +0.10, +1.05,
+1.51 in feature order). In words: the local model says the agent
pushes right here mainly because the pole leans right — the angle term
is what tips the linear policy's score positive against the
left-of-centre cart position — and both policy inputs are locally
causal with positive effects, so moving either further right would
strengthen the push-right tendency. The two outgoing local edges from
`push` are physically coherent: pushing right increases the cart's
rightward velocity (+0.39) and reduces the pole's angular velocity
(−0.58), i.e. it drives the cart under the falling pole. The small
`cart_velocity -> cart_position` weight (+0.02) matches the 0.02 s
integration step: one unit of extra velocity moves the cart about
0.02 units in one step. Neither velocity variable is a local parent
of `push` at this state, which matches the policy: the linear rule
uses only position and angle. Note that `pole_velocity` has a
non-zero single-row ITE for `push` (+1.07) yet is not locally causal;
local causality is a cluster-level call in `local_treatments`, not a
single-row ITE test.

Caveats, in order of importance. (1) The local graph is sensitive to
the query scale. The HTE trees were fitted on standardized data while
the notebook queries them with the raw row; a diagnostic that
standardizes the query row instead (global scaler, numeric columns
only) changes the local model on all five targets — `push` keeps only
`cart_position` and `push`, losing `pole_angle`, and three targets
lose all local causes. The case study above follows the notebook's
raw-query convention, which is also what the fidelity evaluation uses,
but the local explanation must not be read as scale-robust. The
diagnostic is recorded in full in `local_case_study.json`.
(2) ITE contrasts are +1 raw unit per state column (0 -> 1 for `push`),
so magnitudes are not unit-free importances across columns with
different scales, and the local self-effect magnitudes in particular
should not be given a physical reading. (3) No BART action prediction
is reported for this state: the SCM was fitted on standardized data,
and predicting on the raw query row would mix scales; only the
recorded replay actions are quoted. (4) As the paper states (§4.3.3),
the local model is a behavioural surrogate of the heuristic policy
over collected trajectories, not the policy's internal reasoning.

## GES structure learning — removed 2026-11-16

Note 2026-11-16: the GES structure-learning runs of 2026-11-12 (group 3a) were removed from the repo together with the old extension direction; the results remain in git history. The PC/FCI wall-clock timings in `metrics.json` are untouched replication baselines.

## Timing comparability

- BART timing is the sum of isolated target-process elapsed times, not the paper's single in-memory run.
- CartPole PC/FCI use full Fisher-Z wall-clock on the replay representation; LunarLander follows its timing notebook's eight state columns.
- PongDuel's raw twenty state columns are singular due to duplicate/one-hot dependent columns. PC/FCI therefore ran on a numerically independent ten-column state basis. This is explicitly not directly comparable to the paper's reported timing.
- The paper numbers should be used only as reference: policy heuristics, seed, platform, package versions and timing instrumentation differ.

## Audit artifacts

- [CartPole results](./results/cartpole/) and [CartPole split rerun](./cartpole/)
- [LunarLander results (200 episodes)](./lunarlander/results/lunarlander/) — full report: [BAO-CAO-LUNARLANDER-200EP.md](./lunarlander/BAO-CAO-LUNARLANDER-200EP.md)
- [PongDuel results](./results/pongduel/) — valid-set mechanism: [BAO-CAO-PONGDUEL.md](./pongduel/BAO-CAO-PONGDUEL.md)
- [MicroRTS reports (200 + 500 episodes)](./microrts/results/)
- [Recomputed baselines (correction 2026-11-12)](./results/baselines_recomputed.md) ([JSON](./results/baselines_recomputed.json), [script](./scripts/recompute_baselines_weighted_f1.py))
- [LunarLander BART weighted-F1 (200 episodes)](./lunarlander/results/lunarlander/bart_fidelity_weighted.json) ([script](./scripts/recompute_lunarlander_bart_weighted_f1.py))
- [CartPole baselines aligned to the BART split](./results/baselines_aligned.md) ([JSON](./results/baselines_aligned.json), [script](./scripts/align_cartpole_baselines_to_bart_split.py))
- [Global causal graph plots (Drive)](https://drive.google.com/drive/folders/1_bpPrzqfPPgjwxBRsK8xZWuQkvoj0Kcx) ([plotting script](./scripts/plot_muc3_graphs.py)); [CartPole local case study data](./results/cartpole/local_case_study.json) ([script](./scripts/local_case_study_cartpole.py))
- [Errors](./notes/errors.md), [fixes](./notes/fixes.md), [blockers](./notes/blockers.md)
