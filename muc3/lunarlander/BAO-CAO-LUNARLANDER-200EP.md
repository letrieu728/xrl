# LunarLander — chạy lại 200 episode theo §5.1 (Mục 3 CausalXRL, G1+G7)

Báo cáo hoàn thành: 2026-11-21 ~23:40 +07. Bằng chứng đầy đủ (replay,
checkpoint từng target, log chạy) nằm ở thư mục làm việc cục bộ của
nhóm; bản merge trong repo: `muc3/lunarlander/`.

## 1. Thu thập dữ liệu — 200 episodes

- Script: bản copy của `muc3/scripts/lunarlander_collect.py`, chỉ đổi
  `N_EPISODES` 30 → 200. Cùng PD-controller policy, cùng seed 99,
  cùng gym 0.21.0 / box2d-py 2.3.8, cùng `step3-scratch/venv`
  (rpy2 3.5.17) + `R_LIBS_USER=~/workspace/R-lib` (dbarts 0.9.34).
- Kết quả (`results/lunarlander/replay.npz`,
  sha256 `d3a0b83aabfb7556906df35ef5b32fbccec012b02660b7b8ffedab172bdd6430`):
  **200 episodes, 50.141 transitions**.
  Độ dài episode: mean 251,7; min 93; max 1.000 (có episode chạm trần
  TimeLimit 1.000 bước — hành vi này giống hệt script gốc).
  Phân phối action: do_nothing 25.680, fire_left 2.736, fire_main 19.195,
  fire_right 2.530.
- Thu thập mất ~19 s. Log: `logs/collect.log`.

### ⚠️ Lưu ý tái lập cross-platform (Box2D)

- State lệch ~1e-6 ngay từ hàng đầu tiên (max diff 5,7e-06 trong 100
  hàng đầu) so với replay thu trên Windows — sai số dấu phẩy động của
  Box2D khác nhau giữa bản build Windows và Linux (VM này), rồi khuếch
  đại hỗn loạn qua các episode. Đây là giới hạn tái lập cross-platform,
  KHÔNG phải lỗi setup: script/policy/seed/gym version đều giống hệt.
- Hệ quả: số 200-ep dưới đây là dữ liệu đúng-protocol trên nền tảng
  Linux này; nó không đồng nhất từng bit với replay thu trên Windows.

## 2. Đo scaling BART trước khi commit chạy dài

- Đo 1 target structure (target 0 = x) trên replay 50.141 rows:
  **842,2 s**. Causes target 0: `[x, vx]`.
- Ngoại suy bằng tỉ lệ này: structure 12 target ≈ 2,82 h; masks ≈ 0,52 h;
  scores ≈ 2,10 h; **tổng ≈ 5,44 h < ngưỡng 6 h → quyết định CHẠY FULL**.
- Thực tế đo được (tổng thời gian tính toán BART thuần, từ các file JSON):
  structure 11.701,5 s = **3,25 h**; masks 2.235,6 s = **0,62 h**;
  scores 7.179,8 s = **1,99 h**; **tổng 21.117 s ≈ 5,87 h** — khớp ngoại
  suy trong ~8%. Chi tiết trong `logs/scaling_measurement.json`.
- Lưu ý: thời gian tường (wall-clock) dài hơn nhiều do VM reboot 4 lần
  (~16:42, ~18:45, ~20:44, ~22:46 — SIGTERM) và tranh chấp ~1,5 CPU +
  RAM với các tiến trình song song. Mọi bước đều resume-safe (bỏ qua output
  đã có) nên không mất kết quả nào sau mỗi lần reboot.

## 3. Kết quả fidelity (200 episode, đúng protocol notebook)

| Metric (test set) | 200 ep | Paper Table 1 | Gap còn lại |
|---|---|---|---|
| Accuracy | **83,11%** | 88,7 | −5,59 pp |
| Weighted F1 (§5.2) | **82,69%** | 86,6 | **−3,91 pp** |
| Macro-F1 | **72,80%** | — (paper không báo) | — |

- Valid samples: **50.140** (toàn bộ ứng viên đều valid);
  test samples: **20.056** (split 60/40, seed 10, stratify — đúng
  notebook của tác giả).
- Weighted F1 tính bằng bản copy của script recompute gốc
  (`scripts/recompute_lunarlander_bart_weighted_f1.py`, chỉ sửa chuỗi
  mô tả dữ liệu/đường dẫn cho run 200-ep). Kiểm chứng nội bộ đều đạt:
  accuracy/macro-F1 tái tính khớp `bart_fidelity.json` tuyệt đối (diff
  0,0); split tái tạo từ replay+masks khớp checkpoints; đổi prior sang
  train-set priors: **0 predictions thay đổi**. File:
  `results/lunarlander/bart_fidelity_weighted.json`.
- Per-class F1: do_nothing 87,74%; fire_left 63,43%; fire_main
  81,93%; fire_right 58,10% (recall fire_right 45,6%).
  Confusion matrix đầy đủ trong `bart_fidelity_weighted.json`.
- Rows không có local cause nào active (dùng prior của tập test):
  **275/20.056**.

### Kết luận về gap G7: CHƯA ĐÓNG

- Gap weighted-F1 so với paper còn **−3,91 pp**; gap accuracy còn
  −5,59 pp. **200 episode một mình KHÔNG đưa LunarLander về khớp
  paper.** Nguyên nhân phần lệch còn lại chưa xác định.

## 4. Baselines trên cùng dữ liệu/split (t→t+1, 60/40, seed 10)

| Baseline | 200 ep acc / macro-F1 |
|---|---|
| LogisticRegression | **77,88% / 63,99%** |
| DecisionTree | **82,08% / 70,41%** |

- BART 200-ep (83,11% / 72,80% macro) vẫn trên cả hai baseline.
  (Baseline ở đây là số của lần chạy thu thập, macro-F1; chưa tính lại
  weighted-F1 theo protocol notebook ở quy mô này.)
  File: `results/lunarlander/metrics.json`.

## 5. Đồ thị structure — số cạnh và danh sách (12 targets)

**Tổng: 56 cạnh.** PC 6,29 s / FCI 5,09 s (state-only, 8 cột).

| Target | Causes 200-ep (số) |
|---|---|
| 0 x | x, vx (2) |
| 1 y | y (1) |
| 2 vx | vx, angle, left_contact (3) |
| 3 vy | vy, do_nothing (2) |
| 4 angle | angle, angular_velocity, left_contact, right_contact (4) |
| 5 angular_velocity | angular_velocity, left_contact, right_contact, fire_right_engine (4) |
| 6 left_contact | y, vy, angle, angular_velocity, left_contact, right_contact (6) |
| 7 right_contact | y, vy, angle, angular_velocity, left_contact, right_contact (6) |
| 8 do_nothing | y, vy, angle, left_contact, right_contact, do_nothing, fire_main_engine (7) |
| 9 fire_left_engine | vx, vy, angle, angular_velocity, left_contact, right_contact, fire_left_engine, fire_main_engine (8) |
| 10 fire_main_engine | x, y, vy, left_contact, right_contact, fire_main_engine (6) |
| 11 fire_right_engine | vx, angle, angular_velocity, left_contact, right_contact, fire_main_engine, fire_right_engine (7) |

- ⚠️ Caveat bắt buộc: `infer_causes_hte` dùng `train_test_split`
  KHÔNG seed nên cause sets dao động giữa các lần chạy ngay cả trên
  cùng dữ liệu (masks/scores cho cause sets khác structure targets).
  Vì vậy **không nên đọc từng cạnh như "phát hiện" chắc chắn**.
- Riêng trong run 200-ep này, 3 lần gọi `infer_causes_hte` độc lập cho
  cùng 1 action target cũng cho cause sets khác nhau (xem
  `fidelity_scores/action_*.json` vs `fidelity_masks/action_*.json`
  vs `targets/target_*.json`) — đúng như audit G2 đã cảnh báo.

## 6. Sự cố trong quá trình chạy (đã xử lý, không mất kết quả)

1. **VM reboot 4 lần** (~16:42, ~18:45, ~20:44, ~22:46): mọi job nền bị
   SIGTERM giữa chừng. Runner `run_full.py` resume-safe nên chỉ chạy
   lại bước dở; toàn bộ target/mask/score đã xong đều còn nguyên.
2. **R biến mất tạm thời sau mỗi reboot** (`/usr/bin/R` không tồn tại
   1–3 phút đầu, có lần tới 13 phút): các lần restart ngay sau reboot
   lỗi rc=1 ở import rpy2. Chờ vài phút rồi chạy lại là hết.
3. **Mask action 11 chết 3 lần SIGBUS (exit 135) lúc khởi động**
   (19:45–19:46): VM chỉ còn 144–382 MB RAM trống do các tiến trình
   song song giữ ~1,73 GB và ~0,40 GB. Không phải lỗi script (actions 8–10
   chạy cùng code path đều xong). Retry lúc RAM trống 514 MB thì chạy
   xong trong 645,9 s. Không kill job của tiến trình khác.
4. **Score action 8 bị OOM-kill (SIGKILL) sau 1.541,7 s** (21:25):
   lúc đó các tiến trình song song giữ ~2,0 GB + ~0,4 GB. Sửa trong bản
   copy của đợt chạy này (`scripts/lunarlander_fidelity_action_scores.py`,
   ghi rõ trong docstring): `del surrogate; gc.collect(); R gc()`
   sau mỗi surrogate fit — cùng calls/dữ liệu/toán, chỉ giải phóng
   fit dbarts (`keeptrees=T`, yhat.train 500×~30k) trước khi fit tiếp.
   Retry xong trong 2.122,1 s. Script gốc trong muc3 không động vào.
- Tổng thời gian BART thuần: structure 3,25 h + masks 0,62 h + scores
  1,99 h ≈ **5,87 h** (chưa tính thời gian chờ reboot/tranh chấp).

## 7. Môi trường / provenance

- Python: `~/workspace/step3-scratch/venv` (Python 3.12.3, rpy2 3.5.17,
  gym 0.21.0, box2d-py 2.3.8, numpy 2.5.4, scikit-learn 1.9.1);
  R 4.3.3, dbarts 0.9.34 (`~/workspace/R-lib`); authors' repo copy
  `~/workspace/step3-scratch/causal-xrl-copy` (bản copy thường, không
  có .git; audit ghi commit ae9096e).
- CPU-only, $0, không Modal, không API trả phí.
- Runner: `run_env.sh` (set PYTHONPATH + R_LIBS_USER) +
  `run_full.py` (chạy tuần tự, resume-safe, ghi `logs/full_run.log`).

## 8. File trong repo (`muc3/lunarlander/`)

- `results/lunarlander/collection_metadata.json`
- `results/lunarlander/bart_fidelity.json`
- `results/lunarlander/bart_fidelity_weighted.json`
- `results/lunarlander/metrics.json`
- `logs/scaling_measurement.json`
- Báo cáo này: `BAO-CAO-LUNARLANDER-200EP.md`

Bằng chứng đầy đủ (replay.npz, checkpoint từng target/mask/score,
script của đợt chạy, log đầy đủ, manifest sha256) nằm ở thư mục làm
việc cục bộ của nhóm. Script của đợt chạy là bản copy từ `muc3/scripts/`
(+ recompute weighted-F1); chỉ 3 chỗ khác bản gốc, đều ghi chú trong
file: `lunarlander_collect.py` (N_EPISODES=200),
`lunarlander_metrics.py` ("episodes": 200 trong output),
`lunarlander_fidelity_action_scores.py` (gc sau mỗi surrogate fit).

## 9. Sẵn sàng merge vào Mục 3?

**CÓ, với nhãn rõ ràng sau:**

- Số fidelity 200-ep (accuracy 83,11%, weighted-F1 82,69%,
  macro-F1 72,80%; test n=20.056) **đã kiểm chứng** (tái tính khớp
  tuyệt đối, split tái tạo khớp, prior sensitivity 0 thay đổi) và là
  số chính của LunarLander trong Mục 3, kèm chú thích: dữ liệu thu
  bằng cùng script/policy/seed 99 nhưng trên Linux (Box2D không tái
  lập bit-by-bit với bản thu trên Windows); đây là **một** thực hiện
  ngẫu nhiên của BART (single seed, cause sets dao động giữa các lần
  chạy).
- Số cạnh đồ thị 56 ghi kèm caveat §5 — không trình bày từng cạnh như
  kết luận chắc chắn.
- Gap G7 **chưa đóng**: còn −3,91 pp weighted-F1 và −5,59 pp accuracy
  so với paper. Không ghi "đã khớp paper". Nguyên nhân phần lệch còn
  lại chưa xác định.
