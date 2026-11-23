# TRACK A — Multi-seed BART + CartPole split fix + timestep diagnostic

Báo cáo Track A, Mục 3 CausalXRL fixes (audit: `../AUDIT.md`, gaps G2, G5, G6, G10-phụ).
Ngày chạy: 21–22/11/2026 (giờ log UTC; +07:00 = UTC+7). CPU-only, $0, không Modal, không API trả phí.
**Không ghi đè file Mục 3 gốc** — mọi output mới nằm dưới thư mục này.
Tóm tắt số liệu đầy đủ (machine-readable): `summary/track_a_summary.json`.
Manifest SHA-256 mọi file output: `summary/sha256_manifest.txt` (247 entries).

## Môi trường chạy (đã xác minh)

- BART venv: `~/workspace/step3-scratch/venv` (Python 3.12.3, numpy 1.26.4, scikit-learn 1.5.2),
  `R_HOME=/usr/lib/R`, `R_LIBS=~/workspace/R-lib`, R 4.3.3, **dbarts 0.9.34** (qua rpy2 3.5.17).
- Timing PC/FCI/GES chạy bằng `~/workspace/g3a-work/ges-venv` (causal-learn 0.1.4.8, numpy 2.5.4,
  scikit-learn 1.9.1) vì venv BART không có causal-learn.
- Repo tác giả: `~/workspace/step3-scratch/causal-xrl-copy` (yanmluk/causal-xrl @ ae9096e).
- Script gốc Mục 3 được **copy và tham số hoá** (`scripts/`), không sửa bản gốc.
- VM ~1,5 CPU chia sẻ, các track B/C/E chạy song song → thời gian wall-clock dưới tải chung,
  **không phải benchmark sạch**; xem caveat ở từng mục.

## 1. Multi-seed BART (G2) — seeds {99, 1, 2, 3}

Thu thập mới rollout seeds 1, 2, 3 bằng đúng policy gốc (CartPole linear rule, 200 ep;
LunarLander PD controller, 30 ep). Mỗi seed: structure BART per-target `infer_causes_hte`
+ fidelity BART + LR/DT baseline tính lại trên cùng dữ liệu/split.
Seed 99 là số Mục 3 gốc (tham chiếu, không chạy lại).

### CartPole (200 ep, split stratified, test_size=0.4, random_state=10)

| Seed | Transitions | BART acc / F1 | Valid / test | Cạnh | Structure | LR acc / F1 | DT acc / F1 |
|---|---|---|---|---|---|---|---|
| 99 (gốc) | 6.115 | 91,62% / 91,50% | 6.114 / 2.446 | 13 | 242,19 s | 90,43% / 90,22% | 95,42% / 95,32% |
| 1 | 6.067 | 91,59% / 91,62% | 6.005 / 2.402 | 13 | 540,09 s | 89,34% / 89,41% | 94,63% / 94,62% |
| 2 | 6.250 | 91,92% / 91,76% | 6.249 / 2.500 | 13 | 546,99 s | 90,36% / 90,18% | 94,24% / 94,08% |
| 3 | 5.985 | 91,65% / 91,58% | 5.984 / 2.394 | 12 | 334,14 s | 89,97% / 89,85% | 94,19% / 94,19% |
| **Mean ± std (n=4)** | — | **91,69% ± 0,15pp / 91,62% ± 0,11pp** | — | **12,75 ± 0,50** | 415,85 ± 152,17 s | — | — |

Paper Table 1 CartPole: BART 91,4% / 91,6%.

### LunarLander (30 ep, split stratified, test_size=0.4, random_state=10)

| Seed | Transitions | BART acc / wF1 / macro-F1 | Valid / test | Cạnh | Structure | LR acc / wF1 | DT acc / wF1 |
|---|---|---|---|---|---|---|---|
| 99 (gốc) | 7.382 | 82,80% / 81,52% / 64,10% | 7.381 / 2.953 | 44 | 1.086,40 s | 77,21% / 76,24% | 79,14% / 79,06% |
| 1 | 8.274 | 82,60% / 82,55% / 76,49% | 8.273 / 3.310 | 39 | 1.845,05 s | 75,98% / 75,94% | 79,37% / 79,43% |
| 2 | 7.016 | 83,36% / 82,73% / 70,41% | 7.015 / 2.806 | 45 | 1.630,05 s | 80,22% / 79,27% | 78,87% / 78,90% |
| 3 | 7.373 | 85,55% / 84,63% / 67,32% | 7.372 / 2.949 | 48 | 1.648,93 s | 81,52% / 81,04% | 81,72% / 81,86% |
| **Mean ± std (n=4)** | — | **83,58% ± 1,36pp / 82,86% ± 1,30pp / 69,58% ± 5,28pp** | — | **44,00 ± 3,74** | 1.552,61 ± 325,65 s | — | — |

Paper Table 1 LunarLander: BART 88,7% / 86,6% (wF1). wF1 DT/LR từng seed xem `summary/track_a_summary.json`.

### Điều tốt lên / điều không tốt lên (G2)

- **Tốt lên — CartPole rất ổn định:** fidelity 4 seed nằm trong dải hẹp 91,59–91,92%
  (std 0,15pp), số cạnh 12–13. Số seed 99 (91,62%) là đại diện tốt, không phải may mắn một lần.
  BART vẫn đứng giữa LR (~90%) và DT (~94–95%) ở mọi seed — thứ hạng không đổi.
- **Tốt lên — LunarLander, trung bình cao hơn seed 99:** mean accuracy 83,58% (seed 99: 82,80%),
  wF1 mean 82,86% (seed 99: 81,52%). Cả 3 seed mới đều ≥ seed 99 ở cả accuracy và wF1.
- **Không tốt lên — LunarLander vẫn lệch paper:** mean wF1 82,86% vẫn thấp hơn paper 86,6%
  (−3,7pp); ngay cả seed tốt nhất (seed 3: 84,63%) vẫn dưới paper. Lệch này là hệ quả của
  G1 (30 thay vì 200 ep) + G3 (PD controller thay vì agent đã train) — Track B + Track E xử lý,
  không phải Track A.
- **Không ổn định — macro-F1 LunarLander dao động mạnh:** 64,10% (seed 99) → 76,49% / 70,41% /
  67,32% (std 5,28pp). Macro-F1 nhạy với recall của 2 class hiếm (fire_left/right engine);
  đừng trích macro-F1 đơn seed làm số chính. wF1 ổn định hơn nhiều (std 1,30pp).
- **Không ổn định — số cạnh đồ thị:** LunarLander 39–48 cạnh (std 3,74); CartPole 12–13.
  Cause set từng target dao động giữa các lần chạy ngay cả trên cùng dữ liệu
  (split không seed trong `infer_causes_hte` + R BART sampling) — bằng chứng trực tiếp:
  smoke-test refit target 0 CartPole seed 99 cho causes `[cart_position, cart_velocity]`,
  khác list đã lưu `[cart_position, cart_velocity, pole_angle]`.
- **Caveat thời gian:** structure các seed mới chậm hơn hẳn seed 99 gốc (CartPole ~540 s
  vs 242 s; LunarLander ~1.630–1.845 s vs 1.086 s) vì chạy dưới tải chung với track B/C/E,
  không phải vì dữ liệu khó hơn. Đừng so thời gian tuyệt đối giữa các lần chạy này.

## 2. CartPole split fix (G6) — BART fidelity trên split không stratify của notebook

Chạy lại BART fidelity trên đúng replay seed-99 gốc với split của notebook tác giả
(`test_size=0.4, random_state=10`, **không** stratify) để BART và baseline chung test rows.

| | BART accuracy | BART F1 | Valid / test | Action global causes |
|---|---|---|---|---|
| Gốc (stratified) | 91,62% | 91,50% | 6.114 / 2.446 | cart_position, pole_angle, push |
| **Chạy lại (unstratified, notebook)** | **92,86%** | **92,70%** | 6.091 / 2.437 | cart_position, pole_angle, push |

Baseline trên **cùng** split unstratified + cùng valid mask (6.091 rows):
LR 90,64% / F1 90,40%; DT 95,45% / F1 95,29%.
(Để so sánh: baseline tính lại trước đây trên toàn bộ 6.114 candidate với split này cho
LR 89,62% / DT 93,83% — khác vì quần thể khác (all-candidates vs valid-mask); số trong
bảng trên mới là số chung test rows với BART.)

- **Tốt lên:** BART và baseline giờ chung test rows — so sánh BART-vs-baseline trong Mục 3
  không còn caveat split nữa. Thứ hạng giữ nguyên: LR < BART < DT.
- **Không kết luận được:** +1,24pp accuracy **không** chứng minh split unstratified tốt hơn.
  Lần refit này đồng thời đổi SCM action (valid 6.091 vs 6.114) vì `infer_causes_hte`
  không seed — delta trộn lẫn hiệu ứng split + nhiễu refit. Số unstratified này là số
  **đúng protocol notebook** nên dùng cho Mục 3, nhưng đừng ghi "đổi split làm tăng 1,24pp".

## 3. Timestep diagnostic (G5) — CHỈ LÀ DIAGNOSTIC, không phải đồ thị đã sửa

Thu thập lại seed 99 **cùng seed/policy, kèm cột timestep** (số bước đã trôi trong episode,
0-based); states+actions kiểm chứng **giống hệt** replay gốc (sha khác chỉ vì file npz nén
lại, nội dung states/actions bằng nhau từng phần tử). Thêm timestep làm cột input thứ 6
cho structure learning, target vẫn là 5 cột t+1 gốc.

- Đồ thị diagnostic: **12 cạnh** vs 13 cạnh đã lưu. Thêm: `pole_angle -> pole_velocity`,
  `pole_velocity -> cart_velocity`. Mất: `cart_position -> pole_angle`,
  `pole_angle -> cart_velocity`, `pole_velocity -> pole_angle`.
- **Timestep KHÔNG là cause của target nào.**
- Kết luận: edge set đổi, nhưng timestep không gây ra — đổi là nhiễu refit (xem G2:
  refit trên cùng dữ liệu đã đổi cause set). **Không đổi số liệu chính theo kết quả này.**
  Chi tiết từng target: `seed99/cartpole-timestep/timestep_comparison.json`.

## 4. Timing 5-run (G10-phụ) — PC / FCI / GES trên replay seed-99

Wall-clock đầy đủ, causal-learn thuần (không phải simulated timer của notebook tác giả),
5 lần mỗi thuật toán. Ma trận như metrics gốc: CartPole [states, action]; LunarLander
chỉ states (8 cột). GES edges ổn định tuyệt đối qua 5 lần (CartPole 7/7/7/7/7,
LunarLander 18/18/18/18/18).

| Env | PC (s) | FCI (s) | GES (s) | GES edges |
|---|---|---|---|---|
| CartPole | 0,086 ± 0,029 | 0,143 ± 0,038 | 0,189 ± 0,004 | 7 (toàn undirected) |
| LunarLander | 0,783 ± 0,273 | 2,153 ± 1,008 | 1,817 ± 0,723 | 18 |

Số Mục 3 gốc để tham chiếu: CartPole PC 0,076 s / FCI 0,061 s; LunarLander PC 0,197 s / FCI 0,799 s.
Mean 5-run cao hơn số đơn gốc (đặc biệt FCI LunarLander 2,15 s vs 0,80 s) — đo dưới tải chung
với track B/C/E, std lớn (FCI ±1,0 s) phản ánh đúng điều đó. **Không dùng các số này để
"khớp" Table 1** — timer của tác giả là simulated, không so được. Chi tiết:
`seed99/timing/timing_5run.json`.

### BART structure timing (thêm)

- CartPole 5 lần chạy: **445,45 ± 147,47 s** (242,19 lưu sẵn; 563,83 lặp lại seed 99;
  540,09 / 546,99 / 334,14 seeds 1–3). Spread lớn = tải VM chung, không phải phương sai
  của thuật toán.
- LunarLander 4 lần chạy: **1.552,61 ± 325,65 s** (1.086,40 lưu sẵn; 1.845,05 / 1.630,05 /
  1.648,93 seeds 1–3). **Không chạy lần thứ 5** (thêm ~30 phút mà không cho thông tin mới
  ngoài spread 4 lần đã có) — ghi rõ là 4 lần, không ghi 5.

## Kết luận merge vào Mục 3 — cái nào đã verify, sẵn sàng merge

**Sẵn sàng merge (đã verify, có provenance đầy đủ):**

1. **CartPole multi-seed (G2):** mean ± std 91,69% ± 0,15pp acc / 91,62% ± 0,11pp F1 (n=4),
   cạnh 12,75 ± 0,50. Số seed 99 giữ nguyên làm số chính; thêm mean ± std làm khoảng tin cậy.
2. **LunarLander multi-seed (G2):** mean ± std 83,58% ± 1,36pp acc / 82,86% ± 1,30pp wF1
   (n=4), cạnh 44,00 ± 3,74. Ghi rõ macro-F1 dao động mạnh (69,58% ± 5,28pp) — không dùng
   macro-F1 đơn seed làm số chính.
3. **CartPole split fix (G6):** BART fidelity 92,86% / 92,70% trên split unstratified của
   notebook, baseline cùng split (LR 90,64% / DT 95,45%). Đây là số đúng protocol notebook,
   thay cho số stratified 91,62% / 91,50% trong so sánh BART-vs-baseline. (Giữ số stratified
   trong lịch sử; đừng ghi "tăng 1,24pp nhờ đổi split".)
4. **Timing 5-run PC/FCI/GES (G10-phụ):** mean ± std ở bảng §4, ghi rõ là wall-clock dưới
   tải chung, không so với Table 1.
5. **BART structure timing:** CartPole 445,45 ± 147,47 s (5 lần), LunarLander 1.552,61 ±
   325,65 s (4 lần) — ghi rõ điều kiện đo.

**Không merge / chỉ ghi chú:**

6. **Timestep diagnostic (G5):** chỉ là diagnostic — timestep không là cause của target nào;
   edge set đổi là nhiễu refit. Không đổi đồ thị chính.

**Chưa xong / ngoài phạm vi Track A:**

- Lệch LunarLander vs paper (−3,7pp wF1) vẫn còn — chờ Track B (200 ep) + Track E (DQN agent).
- Không chạy 5× BART cho PongDuel (theo đúng chỉ định: infeasible); không chạy 5× BART
  LunarLander lần thứ 5 (4 lần đã đủ).

## Sự cố trong lúc chạy (ghi để lần sau tránh)

- VM restart 3 lần trong lúc chạy (16:42, 18:45, 20:44 UTC); mỗi lần kill orchestrator.
  Orchestrator resume được từ marker + file JSON đã có nên không mất kết quả, chỉ mất thời gian.
  Sau mỗi restart, R biến mất khỏi `/usr/lib/R` và phải đợi apt replay cài lại (5–20 phút);
  relaunch sớm dính lỗi `libR.so: cannot open shared object file`.
- Một lần child BART chết SIGBUS (rc=-7) khi RAM khả dụng chỉ ~325 MB (track B/E chạy BART
  cùng lúc, mỗi process ~1–2,2 GB RSS). Đợi RAM thoáng (>1,1 GB free) rồi relaunch thì chạy được.
- 2 bug script tự phát hiện và sửa giữa chừng (không ảnh hưởng số đã chạy xong):
  (a) `bart_target.py`: timestep.npy dài hơn replay_t đúng 1 dòng (dòng cuối không có t+1)
  → slice `[:len(replay_t)]`, ghi chú vào JSON; (b) `run_track_a.py`: LunarLander baseline
  truyền nhầm file predictions (không có key `valid_indices`) → đổi sang
  `fidelity_scores/action_8.npz`.
- Timing phải chạy bằng ges-venv (causal-learn 0.1.4.8) vì venv BART không có causal-learn.

## Danh sách file

- `scripts/` — `common.py`, `collect.py`, `bart_target.py`, `cartpole_fidelity.py`,
  `lunarlander_mask.py`, `lunarlander_score.py`, `lunarlander_aggregate.py`,
  `baselines.py`, `timing.py`, `run_track_a.py` (orchestrator, resume được),
  `summarize.py`.
- `logs/` — `orchestrator.log`, `collect.log`, `splitfix.log`, `timestep.log`,
  `timing.log`, `cartpole_seeds.log`, `lunarlander_seeds.log`, `orchestrator_stdout*.log`,
  `stage_*.done.json` (6 stage).
- `seeds/{1,2,3}/{cartpole,lunarlander}/` — replay.npz + collection_metadata.json +
  targets/ (5 CartPole / 12 LunarLander) + bart_fidelity*.json (+ predictions .npz) +
  baselines_stratified.json; LunarLander thêm fidelity_masks/ + fidelity_scores/ +
  bart_fidelity_predictions.npz.
- `seed99/cartpole/` — BART fidelity unstratified + baselines cùng split (G6).
- `seed99/cartpole-recollect/` — replay seed 99 thu lại + timestep.npy (G5).
- `seed99/cartpole-timestep/` — structure 5 target với timestep + timestep_comparison.json.
- `seed99/cartpole-repeat/` — structure seed 99 lặp lại (lần BART thứ 5 cho timing).
- `seed99/timing/` — timing_5run.json (PC/FCI/GES ×5).
- `smoke-test/` — 1 target CartPole seed 99 kiểm tra setup (causes khác list lưu sẵn —
  bằng chứng refit noise, xem §1).
- `summary/` — track_a_summary.json + sha256_manifest.txt.
- `README.md` — file này.
