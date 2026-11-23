# Track E — Báo cáo cuối cùng: Thu thập dữ liệu bằng agent đã train (Mục 3 fixes, gap G3)

Ngày hoàn thành: 2026-11-22 ~04:52 UTC (11:52 +07). Tác giả: subagent Track E (resume).
Mọi số dưới đây đã được kiểm chứng độc lập — xem `verification_report.json`
và `scripts/verify_track_e.py`. Chi phí: CPU-only, $0, không Modal, không API trả phí.
Không ghi đè `~/workspace/xrl-audit/repo/muc3/` (đã kiểm chứng nguyên vẹn).

## 0. Kết luận trước hết — đây là kết quả ÂM TÍNH cho giả thuyết G3

Dùng agent DQN đã train thay cho heuristic **không thu hẹp khoảng lệch với paper —
nó làm khoảng lệch RỘNG RA ở cả hai env**:

| Env | Fidelity heuristic (Mục 3 gốc) | Fidelity trained-DQN (Track E) | Paper Table 1 | Gap vs paper: trước → sau |
|---|---|---|---|---|
| CartPole | 91,62% acc / F1 91,50% | **76,87% acc / F1 76,60%** | 91,4 / 91,6 | **0,10 pp → 15,00 pp** (rộng thêm 14,90 pp) |
| LunarLander | 82,80% acc / wF1 81,52% (macro 64,10%) | **65,31% acc / wF1 59,22%** (macro 45,72%) | 88,7 / 86,6 | **5,08 pp → 27,38 pp** (rộng thêm 22,31 pp) |

Đây là số đo thật theo đúng protocol gốc, không phải lỗi chạy. Cơ chế được giải
thích trung thực ở §4. Kết quả này phải được báo cáo như vậy khi merge vào Mục 3 —
không được trình bày như một cải thiện.

## 1. Checkpoint — tìm thấy, verify eval khớp

| Checkpoint | SHA-256 | Verify eval (100 ep, greedy, seed 10000–10099) |
|---|---|---|
| CartPole Double DQN run9 best, ep 1150 (`~/workspace/xrl-g4c-work/dqn_run9_best_checkpoint.pt`) | `1c7e1f7fac3ebe8eab0182015e7c3825ec74b2f788683eae3d72169cc35f52e0` | gymnasium CartPole-v1: **mean 500,0, std 0,0** (khớp đúng 500,0); gym 0.21 CartPole-v0: mean 200,0 (mọi episode chạm cap 200 bước của v0) |
| LunarLander DQN best, ep 850 (`.../causalxrl-muc4-mo-rong/results/lunarlander-dqn/best_checkpoint.pt`) | `7b581ea510f9e86ba774a1b5866b6b6156ed5e10ffbadef7e660e7ef9dc1cce5` | gymnasium LunarLander-v3: **mean 222,0334, std 69,2949** — khớp CHÍNH XÁC tới 1e-12 với final_eval_100ep đã ghi (222,03340358957288); gym 0.21 LunarLander-v2: mean 206,92, std 87,32, ep-length mean 448,22 |

Cả hai checkpoint load nguyên trạng, **không retrain DQN nào**. Lưu ý: checkpoint
LunarLander train trên gymnasium v3, gián đoạn ở ep 873/1000 (best ep 850); thu thập
dùng gym 0.21 (v0/v2) giống hệt heuristic replay — chỉ policy thay đổi, env giữ
nguyên để so sánh công bằng.

## 2. Thu thập (seed 99, 200 episode, loại terminal transition như play())

| Env | Transitions | Ep-length mean [min, max] | Reward mean [min, max] | Thời gian |
|---|---|---|---|---|
| CartPole DQN (v0) | **39.800** (heuristic: 6.115) | 200,0 [200, 200] (heuristic: 31,6 [11, 59]) | 200,0 [200, 200] | 30,1 s |
| LunarLander DQN (v2) | **91.764** (heuristic 30 ep: 7.382) | 459,82 [101, 1000] (heuristic: 247,1 [169, 754]) | 220,46 [−294,24, 305,83] | 657,2 s |

So sánh phân phối (`results/comparison_stats.json`):
- **CartPole:** action ~50/50 như heuristic; nhưng cart_position mean 0,391
  (heuristic 0,005), std 0,366 (heuristic 0,082) — DQN trôi về một phía và giữ đó;
  pole_angle hẹp hơn (std 0,060 vs 0,099), cart_velocity std 0,457 vs 0,927,
  pole_velocity std 0,317 vs 1,192.
- **LunarLander:** action đổi mạnh — do_nothing 24,8% (heuristic 50,1%),
  fire_left 14,2% (heuristic 5,4%), fire_main 49,6% (heuristic 40,1%),
  fire_right 11,4% (heuristic 4,4%). Mọi state std đều nhỏ hơn (điều khiển chặt
  hơn); contact 11–12% (heuristic 18–24%).

## 3. BART structure — trước/sau

| Env | Số cạnh heuristic → trained | Thay đổi chính theo target |
|---|---|---|
| CartPole | **13 → 14** | t0 (`cart_position`) mất `pole_angle`; t2 đổi `cart_velocity` → `pole_velocity`; t4 thêm `cart_velocity`, `pole_velocity` (5 causes). Thời gian BART 2.669,4 s (heuristic 242,2 s). PC 0,03 s; FCI 0,04 s (theo `metrics.json`). |
| LunarLander | **44 → 55** (+11) | t0/t1/t2 giữ nguyên; t3 (`vy`) +4 action; t4 (`angle`) `[vx, angle, angular_velocity]` (−2); t5 (`angular_velocity`) +3 (`right_contact`, `fire_left`, `fire_right`); t6 (`left_contact`) +1 (`angle`); t7 (`right_contact`) +1 (`angle` + `fire_left`, bỏ `x`); t8 (`do_nothing`) đổi `vy` → `y`; t9 (`fire_left`) +2; t10 (`fire_main`) đổi `x` → `y`; t11 (`fire_right`) +2 (`do_nothing`, `fire_main`). Thời gian BART 11.535,3 s (heuristic 1.086,4 s). PC 0,17 s; FCI 0,32 s (8 cột state). |

Chi tiết từng target: `results/{cartpole,lunarlander}/metrics.json`
(`bart_targets`) và `results/summary_comparison.json`.

## 4. Fidelity — trước/sau, và vì sao nó GIẢM

### 4.1 Số liệu

**CartPole** (valid 39.799, test 15.920; heuristic valid 6.114, test 2.446):

| | BART fidelity | LR baseline | DT baseline |
|---|---|---|---|
| Heuristic | 91,62% / F1 91,50% | 90,76% / 90,43% | 98,20% / 98,16% |
| **Trained DQN** | **76,87% / F1 76,60%** | **77,81% / 77,44%** | **92,85% / 92,79%** |

BART nay **thua cả baseline tuyến tính LR** (76,87% < 77,81%).

**LunarLander** (valid 91.763, test 36.706; heuristic valid 7.381, test 2.953):

| | BART acc | BART macro-F1 | BART weighted-F1 | LR acc / macro-F1 | DT acc / macro-F1 |
|---|---|---|---|---|---|
| Heuristic | 82,80% | 64,10% | 81,52% | 77,21% / 59,91% | 78,80% / 62,75% |
| **Trained DQN** | **65,31%** | **45,72%** | **59,22%** | **61,21% / 40,99%** | **66,88% / 60,70%** |

BART acc 65,31% < DT 66,88%; macro-F1 BART 45,72% < DT 60,70%.

**Per-class LunarLander (trained):**

| Action | Precision | Recall | F1 | Support (test) |
|---|---|---|---|---|
| do_nothing | 74,27% | 60,67% | 66,79% | 9.108 |
| fire_left_engine | 86,79% | **14,66%** | 25,09% | 5.197 |
| fire_main_engine | 62,17% | 95,09% | 75,18% | 18.202 |
| fire_right_engine | 68,68% | **8,93%** | 15,81% | 4.199 |

Confusion matrix (hàng true, cột pred):
`[[5526, 39, 3468, 75], [674, 762, 3725, 36], [803, 30, 17309, 60], [437, 47, 3340, 375]]`
— phần lớn fire_left/fire_right thật bị đoán thành fire_main.

### 4.2 Cơ chế (giải thích trung thực, có bằng chứng)

1. **Policy DQN khó bắt chước hơn rule tuyến tính.** DQN là mạng ReLU 2 lớp
   128 ẩn — biên quyết định phi tuyến, gấp khúc. BART local (hồi quy từng
   treatment rồi cộng có trọng số ITE) bắt chước kém hơn hẳn so với rule tuyến
   tính của heuristic CartPole / PD controller của LunarLander. Bằng chứng:
   ngay cả LR cũng rớt mạnh (CartPole 90,76% → 77,81%; LunarLander 77,21% →
   61,21%) — policy mới khó hơn với mọi mô hình; nhưng DT vẫn cao (CartPole
   92,85%, LunarLander 66,88%) vì cây bắt được biên phi tuyến. BART local còn
   thua DT, tức vấn đề nằm ở cả phương pháp local-causal chứ không chỉ ở độ
   khó của policy.
2. **Dữ liệu hẹp hơn.** DQN điều khiển tốt nên state nằm trong vùng hẹp
   (CartPole: pole luôn gần thẳng, cart trôi một phía; LunarLander: mọi state
   std đều nhỏ hơn, contact ít hơn). Vùng hẹp → ít tín hiệu phân biệt cho các
   treatment hiếm. Cụ thể: **10.103/36.706 test rows (27,5%) có total weight
   bằng 0 với fire_right** → score rơi về prior 0,114 → gần như không bao giờ
   được dự đoán → recall 8,93%. Tổng cộng 10.935 test rows có ≥1 action
   zero-weight.
3. **Mất cân bằng action mạnh hơn ở LunarLander** (fire_main 49,6%) → mô hình
   đổ về đa số: fire_main recall 95,09% trong khi fire_left/fire_right
   recall <15%.
4. **Một realisation duy nhất.** Đường BART không có seed (split không seed
   trong `infer_causes_hte`, dbarts không seed) nên cause sets của fidelity
   refit khác structure (vd action 10: refit `[y, vy, left_contact,
   right_contact, fire_left, fire_right]` vs structure `[y, vy, left_contact,
   right_contact, fire_main]`). Track A đa seed sẽ cho biết các số này dao
   động bao nhiêu — không nên kết luận quá chắc từ 1 lần chạy.

## 5. Cái gì tốt hơn, cái gì không

**Tốt hơn / đạt được:**
- Gap G3 đã được fix ở tầng dữ liệu: đúng 200 episode bằng agent đã train cho
  cả 2 env (LunarLander trước đây chỉ 30 episode heuristic — nay 200 episode,
  91.764 transitions, gấp 12,4×); checkpoint đã verify eval khớp (CartPole
  500,0; LunarLander 222,03 khớp tới 1e-12).
- Structure học được nhiều cạnh hơn (CartPole 13 → 14, LunarLander 44 → 55),
  phản ánh policy phức tạp hơn; LunarLander `vy`/`angle`/`angular_velocity`
  học thêm nhiều cause là action.
- Quy trình memory-staged đã chứng minh hiệu quả: script gốc bị OOM-kill 2 lần
  ở ~1.050 s trên replay 91k; bản staged chạy xong toàn bộ 4 action
  (max RSS 1.680 MB ở lần chạy cuối, rc=0).
- Mọi số đã verify độc lập, diff 0,0 (xem §7); Mục 3 gốc nguyên vẹn; $0 chi phí.

**Không tốt hơn / tệ đi:**
- Fidelity GIẢM ở cả 2 env (CartPole −14,75 pp acc; LunarLander −17,49 pp acc,
  −22,30 pp weighted F1). Gap vs paper RỘNG RA, không thu hẹp (§0).
- BART fidelity nay thua baseline (CartPole thua cả LR; LunarLander thua DT
  cả acc lẫn macro-F1).
- LunarLander fire_left/fire_right gần như không dự đoán được (recall 14,7% /
  8,9%).
- PongDuel / MicroRTS không thuộc phạm vi Track E, vẫn chưa fix.

## 6. Sự cố trong lúc chạy (để lại cho các track sau)

- **VM restart #6 ~02:45 UTC 22/11:** chết giữa action 10 stageA (~10 phút).
  R 4.3.3 (cài hệ thống, ephemeral) biến mất; apt boot tự khôi phục sau ~2 phút.
  Resume 02:48:48 UTC bằng `scripts/run_scores_staged.py` (skip output) — giữ
  nguyên action 8–9, chạy lại stageA 10 từ đầu (xong sau 1.761,3 s).
- **VM restart #7 ~04:43 UTC 22/11:** chết giữa action 11 stageB t8 (~2 phút).
  R mất lần nữa, apt boot khôi phục sau ~90 s; verify dbarts 0.9.34 OK rồi resume
  04:45:17 UTC — giữ nguyên t2–t6, chạy tiếp t8–t10 + stageC.
- **Staged scores hoàn thành 04:51:10 UTC**, rc=0, maxrss 1.680 MB. Tổng thời gian
  fidelity LunarLander: masks 2.367,7 s + scores 10.666,4 s = 13.034,1 s (~3,6 h);
  structure 11.535,3 s. Chạy chậm hơn dự kiến do VM chia sẻ CPU với các track
  khác (load nhiều lúc 7–12; stageB có lúc 370 s thay vì ~112 s).
- Lưu ý nhỏ: `bart_fidelity_weighted.json` ghi `"dbarts": "NOT-INSTALLED"` vì
  script đó dò Rscript mà không có `R_LIBS_USER`; thực tế dbarts 0.9.34 đã verify
  chạy được qua rpy2 lúc 04:45 UTC. Không ảnh hưởng số liệu (script đó không
  refit BART).
- Lưu ý số liệu: `PROGRESS.md` §5/§7 ghi PC/FCI CartPole 0,83/0,80 s và
  LunarLander 0,41/0,51 s — không khớp file `metrics.json` đã lưu (CartPole
  0,029/0,042 s; LunarLander 0,17/0,32 s). Báo cáo này lấy số trong
  `metrics.json` làm chuẩn.

## 7. Kiểm chứng độc lập — TẤT CẢ PASS

Chạy `scripts/verify_track_e.py` (đường code riêng, không dùng lại code stage),
kết quả trong `verification_report.json` — **OVERALL: PASS**:

| Kiểm tra | Kết quả |
|---|---|
| CartPole fidelity recompute (vectorised, từ `fidelity_staged/stageA.npz` + `stageB.npz`) | acc diff **0,0**; F1 diff **0,0** (test 15.920, valid 39.799) |
| LunarLander fidelity recompute (từ 4 checkpoint `fidelity_scores/action_{8..11}.npz`, aggregation viết lại) | acc / macro-F1 / weighted-F1 diff **0,0** (test 36.706, valid 91.763); 4 checkpoint chung test/valid/labels |
| So với `bart_fidelity_weighted_predictions.npz` đã lưu | y_true và y_pred khớp hoàn toàn |
| Split reconstruction (từ `replay.npz` + masks) | valid và test khớp checkpoint (trong `bart_fidelity_weighted.json`) |
| Prior-fallback sensitivity (train-set priors như notebook tác giả) | **0 predictions thay đổi** |
| Replay SHA-256 vs `collection_metadata.json` | CartPole `aa5de9f0…` 39.800 transitions ✓; LunarLander `e460e7d3…` 91.764 transitions ✓ |
| Checkpoint SHA-256 sau khi chạy xong | CartPole `1c7e1f7f…` ✓; LunarLander `7b581ea5…` ✓ (khớp metadata) |
| Mục 3 gốc (`~/workspace/xrl-audit/repo/muc3/`, 194 files) | **0 file sửa sau khi track bắt đầu** (15:41 UTC 21/11); file mới nhất trong cây là 2026-11-13. Snapshot SHA-256 sau track: `muc3_snapshot_after_track_e.sha256`. Lưu ý: snapshot `/tmp` lúc đầu track đã mất do VM restart (tmp bị xóa) nên dùng kiểm tra mtime thay thế. |

## 8. Kết quả nào đã verify và sẵn sàng merge vào Mục 3

**Sẵn sàng merge (đã verify đầy đủ, diff 0,0):** toàn bộ số Track E trong
`results/` — `summary_comparison.json` (so sánh trước/sau cả 2 env),
`cartpole/` + `lunarlander/` `metrics.json`, `bart_fidelity.json`,
`lunarlander/bart_fidelity_weighted.json` (+ predictions npz),
`comparison_stats.json`, `verification_report.json`, `MANIFEST.sha256`.
**Điều kiện merge:** báo cáo đúng bản chất âm tính — trained-agent data làm
fidelity GIẢM và gap RỘNG RA (§0, §4); không được trình bày như cải thiện.
Quyết định merge thuộc về Triệu.

**Chưa sẵn sàng / ngoài phạm vi:** PongDuel, MicroRTS (không có agent train được
/ checkpoint tác giả); dao động đa seed (chờ Track A); mọi kết luận từ 1
realisation BART cần ghi rõ là 1 lần chạy.

## 9. File chính + manifest

Manifest đầy đủ (139 files dưới `results/`): `results/MANIFEST.sha256`.
Các file chính:

- `results/summary_comparison.json` — so sánh trước/sau (edges, fidelity,
  baselines, runtime, gap vs paper) cho cả 2 env.
- `results/cartpole/metrics.json`, `results/lunarlander/metrics.json` —
  baselines, edge counts, structure runtimes.
- `results/cartpole/bart_fidelity.json` (76,87% / 76,60%),
  `results/lunarlander/bart_fidelity.json` (65,31% / macro 45,72%),
  `results/lunarlander/bart_fidelity_weighted.json` (wF1 59,22% + per-class +
  confusion matrix + split/prior checks),
  `results/lunarlander/bart_fidelity_weighted_predictions.npz`.
- `results/cartpole/replay.npz` (sha256 `aa5de9f0b1b1440c26c69357bf496edc0926fbbc525756db4660a333aa9fa8a0`,
  39.800 transitions), `results/lunarlander/replay.npz` (sha256
  `e460e7d39dede0f81e74a572da980f63db242463f5b4303a6acf8ca3136a92f0`,
  91.764 transitions).
- `results/{cartpole,lunarlander}/collection_metadata.json` — checkpoint SHA-256,
  hyperparams, episode stats.
- `results/comparison_stats.json` — phân phối state/action heuristic vs trained.
- `results/lunarlander/fidelity_masks/action_{8..11}.json/.npz`,
  `results/lunarlander/fidelity_scores/action_{8..11}.json/.npz`,
  `results/lunarlander/fidelity_scores_staged/` (stageA/stageB checkpoints).
- `results/cartpole/fidelity_staged/` (stageA/B), `results/cartpole/targets/`,
  `results/lunarlander/targets/` (BART structure từng target).
- `results/cartpole/verify_gymnasium_v1.json`, `results/cartpole/verify_gym021_v0.json`,
  `results/lunarlander/verify_gymnasium_v3.json`, `results/lunarlander/verify_gym021_v2.json`
  (checkpoint eval verification).
- `verification_report.json`, `muc3_snapshot_after_track_e.sha256`,
  `PROGRESS.md` (nhật ký), `REPORT.md` (báo cáo này).
- Scripts: `scripts/run_scores_staged.py`, `scripts/lunarlander_scores_stage{A,B,C}.py`,
  `scripts/cartpole_fidelity_stage{A,B,C}.py`, `scripts/lunarlander_fidelity_aggregate.py`,
  `scripts/recompute_lunarlander_bart_weighted_f1.py`, `scripts/merge_results.py`,
  `scripts/verify_track_e.py`.
