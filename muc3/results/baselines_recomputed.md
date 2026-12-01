# Recomputed Mục 3 baselines (correction, 2026-11-12)

LR/DT baselines recomputed from the saved `replay.npz` checkpoints under the
authors' fidelity-notebook protocol. **BART was not rerun.** BART values below
are copied from the existing `bart_fidelity.json` files. The old CartPole
baselines measured a different task (see below); the old `metrics.json` files
are kept unchanged as history.

## Protocol (from the author notebooks, yanmluk/causal-xrl @ ae9096e)

- Valid steps: local causal model has **more than one** non-action cause of
  the action node (`count > 1`, CartPole cell 11; LunarLander cell 11).
  The saved CartPole BART run kept all candidates (6,114/6,114), so all
  t -> t+1 pairs are used here. Per-step masks were not saved; reproducing
  them needs a BART/SCM rerun (out of scope).
- Features: full representation row at t **including action_t**; target:
  **action at t+1** (CartPole cells 13/15; LunarLander cells 13/15).
- Split: `test_size=0.4, random_state=10`; LunarLander stratified
  (cell 15), CartPole unstratified (cell 15). PongDuel follows the
  LunarLander variant -- it has no fidelity notebook, only an inference
  example (`cxrl/jupyter/examples/PongDuel.ipynb`).
- Models: `DecisionTreeClassifier(random_state=1)`;
  `LogisticRegression(random_state=1)` (CartPole: notebook defaults;
  LunarLander/PongDuel: `max_iter=1000`).
- Metrics: accuracy is the notebook metric. Paper F1 is **weighted** for
  multiclass (paper section 5.2: "average='weighted' if multiclass");
  CartPole is binary, so its paper-comparable F1 is binary F1
  (positive class push=1), with weighted F1 alongside.

Recompute environment: scikit-learn 1.9.1, NumPy 2.5.4.

## CartPole-v0

- Replay: 6,115 transitions, 6,114 t -> t+1 pairs, train 3,668 / test 2,446 (test_size=0.4, random_state=10, unstratified).
- Replay SHA-256: `da5e73d17dc3ce749273e7c7f75a2b42f9183b63ed6c4f8f8a7c756a5fa89f09`.

| Model | Accuracy | F1 (paper-comparable) | F1 weighted | F1 macro | F1 binary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (recomputed) | 89.62% | 89.26% | 89.61% | 89.60% | 89.26% |
| Decision Tree (recomputed) | 93.83% | 93.64% | 93.83% | 93.82% | 93.64% |
| BART (from `bart_fidelity.json`, NOT recomputed) | 91.62% | 91.50% (binary F1) | not available | n/a | 91.50% |
| Paper Table 1 (LM / DT / CausalXRL accuracy) | 88.50% / 94.10% / 91.40% | F1 90.00% / 94.60% / 91.60% | | | |

Old (superseded) CartPole baselines from `metrics.json` -- **different task**
(states -> action_t, 20% / seed 99, stratified): LR accuracy 90.76%, F1 90.43%; DT accuracy 98.20%, F1 98.16%. Do not compare them with the notebook-protocol numbers above or with Table 1.

Sensitivity: with the stratified split the group's BART fidelity run used
(same 6,114 pairs, same seed), LR/DT are 90.43% / 95.42% accuracy. The primary numbers above use the notebook's unstratified split,
so their test rows differ from the BART test rows; the sensitivity row shares
the BART test rows exactly.

## LunarLander-v2

LunarLander số chính hiện nay là lần chạy lại **200 episode** (paper §5.1)
trong `muc3/lunarlander/`: 56 cạnh, 50.141 transitions, fidelity BART
83,11% / wF1 82,69% (paper Table 1: 88,7% / 86,6%). LR/DT baseline theo
protocol notebook **chưa tính lại** cho lần chạy 200-ep — không trình bày
số baseline cũ.

## PongDuel-v0

- Replay: 74,445 transitions, 74,444 t -> t+1 pairs, train 44,666 / test 29,778 (test_size=0.4, random_state=10, stratified).
- Replay SHA-256: `4244ab7a81a7a66c981eeee998118be6dc936ee6aa2b92eb475b498e39f81f1d`.

Fidelity PongDuel **không đo được theo protocol của tác giả** (tập valid
rỗng: 0/74.444; phân bố số local cause 0/1/>1 = 59.050/15.394/0) nên bị
bỏ qua; baseline LR/DT cho PongDuel không trình bày. Đồ thị: 53 cạnh,
nguyên nhân của action `[agent1_row]`. Paper Table 1 (LM / DT /
CausalXRL): accuracy 81,50% / 88,30% / 90,20%; F1 81,10% / 88,40% /
90,70% — chỉ làm bối cảnh, nhóm không có số tương đương.

## Old-protocol reproduction check (CartPole)

Rerunning the superseded CartPole task on the same replay reproduces the stored
`metrics.json` baselines exactly (see JSON), confirming the replay data is
unchanged and only the task definition differed.

## Comparability summary

- CartPole baselines: comparable to the notebook protocol and, for binary F1,
  to Table 1's binary case. BART comparison carries the split caveat above.
- LunarLander: số chính là lần chạy 200-ep (`muc3/lunarlander/`,
  83,11% / wF1 82,69% vs Table 1 88,7% / 86,6%); LR/DT baseline theo
  protocol notebook chưa tính lại cho 200-ep.
- PongDuel: fidelity bỏ qua (tập valid rỗng); không có số baseline
  trình bày. Số Table 1 của paper chỉ làm bối cảnh.
