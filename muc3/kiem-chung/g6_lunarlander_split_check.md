# G6-LunarLander split check — NO GAP

Author notebook: `cxrl/jupyter/eval/eval_fidelity_Lunar Lander.ipynb`, cell 15:
```python
X_train, X_test, y_train, y_test = train_test_split(
    features_t, action_tp1, test_size=0.4, random_state=10,
    stratify=action_tp1 if len(np.unique(action_tp1)) > 1 else None)
train_idx, test_idx = train_test_split(
    np.arange(len(valid_steps)), test_size=0.4, random_state=10,
    stratify=action_tp1 if len(np.unique(action_tp1)) > 1 else None)
```
Cells 11–13: the split is applied AFTER the same >1-local-cause valid filter
the group uses (valid_steps, then eval_replay_t = replay.iloc[valid_steps]).

Group: `muc3/scripts/lunarlander_fidelity_action_scores.py::split_indices`:
```python
train, test = train_test_split(
    np.arange(len(valid_indices)), test_size=0.4, random_state=10,
    stratify=valid_labels if len(np.unique(valid_labels)) > 1 else None)
```
Identical: test_size 0.4, random_state 10, stratified on the action labels of
the valid rows. The CartPole gap (notebook unstratified vs group stratified)
does NOT exist for LunarLander — the LunarLander notebook stratifies.
No re-run needed. (Contrast: CartPole notebook cell 15 has NO stratify arg,
which is why the group re-ran CartPole fidelity on the unstratified split:
92.86%/92.70% — see `muc3/cartpole/README.md`.)
