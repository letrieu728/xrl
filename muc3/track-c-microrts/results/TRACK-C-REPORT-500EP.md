# Track C — MicroRTS 500 episodes: BÁO CÁO (tiếp nối round 3)

> **Ghi chú merge (01/12/2026):** Triệu đã quyết định merge số 500-ep vào
> GitHub (letrieu728/XRL) và Drive (gói tài liệu Mục 3) — số 500-ep là số
> chính (đúng protocol của tác giả), số 200-ep giữ làm cột đối chiếu. Đề
> xuất ở §6 dưới đây đã được duyệt theo hướng đó; báo cáo viết (DOCX/PDF)
> và deck không đổi trong đợt merge này.

Tác giả: subagent Track C (round 3, tự động qua watchdog). Phạm vi: mở rộng thu thập 200 → 500 episode theo protocol của tác giả cho các model đã train của họ (email 30/11/2026: "use trained agents to play the game for 500 episodes and record those unique strategy states"), học lại đồ thị và kiểm tra lại fidelity. Quy tắc: CPU-only, $0, không Modal; KHÔNG ghi đè kết quả 100-ep/200-ep; KHÔNG viết vào báo cáo/deck/trang project/repo/Drive — báo cáo trước, Triệu quyết định merge. Số 500-ep là số đo MỚI, không thay thế số headline 200-ep ở bất cứ đâu.

## 0. Tóm tắt một dòng

500 episode đã đủ (protocol của tác giả) — nhưng **fidelity theo protocol của paper VẪN KHÔNG đo được**: valid set vẫn rỗng (A 0/14866, B 0/16665); action có 1 nguyên nhân toàn cục (['timestep']). Đồ thị 22 cạnh (200-ep: 24), Jaccard so với đồ thị 200-ep = 0.353. Fallback GROUP-DEFINED (nofilter, construction A): BART 24,94% / 27,51% wF1 (200-ep: 26,75% / 29,38% wF1).

## 1. Thu thập thêm episode (200 → 500)

| | 200-ep (đã có) | +300 ep round 3 | **Tổng 500-ep** |
|---|---|---|---|
| Episode | 2–201 | 202–501 | **2–501** |
| Seed | 5, 1001–1029 | 1030–1089 | — |
| Transitions | 10.001 | 15.157 | **25.158** |

- Protocol giữ nguyên: map `maps/16x16/basesWorkers16x16.xml`, PPO `agent-3.pt` vs CoacAI, script rollout của nhóm không đổi (`microrts_rollout_actions.py`), chỉ ghi transition khi 12 counts thay đổi (đúng mô tả "unique strategy states" của tác giả).
- Checkpoint `agent-3.pt` SHA-256 `ad21e903…60db` — đã xác minh byte-identical với bản tác giả gửi qua email 30/11/2026 (kiểm chứng 01/12/2026 từ file Triệu tải lên).
- Driver resume-safe: 60 batch × 5 episode (c5b00–c5b59), mỗi batch 1 process riêng, tự bỏ qua batch đã xong khi chạy lại, thử lại 1 lần nếu lỗi rồi đi tiếp; watchdog cron `microrts-500ep-watchdog` (10 phút/lần) giữ driver sống qua các lần VM restart.
- Tính xác định đã kiểm chứng: chạy lại ep 202 (seed 1030) cho đúng 48 transitions / 976 env step như trong batch gốc (48 / 976) — khớp: True.
- Không trùng lặp: 25.158 dòng trong file gộp đều khác nhau (kiểm tra exact-row uniqueness trong merge_500ep.py); episode ID liên tục 2–501.
- Phân bố label action (25.158 transitions): -1: 8.493. 0: 10.235. 1: 2.860. 2: 43. 3: 14. 4: 3.501. 5: 12. (Nhãn −1 = không có action / step không ghi action.)

## 2. Dedup §4.1 (G4) trên 500-ep

- κ đầy đủ 13 chiều (12 counts + timestep): **0 dòng bị loại** (giữ 25.158).
- κ 12 counts (không timestep): **0 dòng bị loại** (giữ 25.158).
- File dedup `results/microrts_merged_500ep_dedup.npz` chứa cùng dữ liệu với file gộp (0 dòng bị loại). Kết luận như 200-ep: cơ chế ghi của nhóm đã thỏa mãn κ(t−1) ≠ κ(t) — G4 vẫn đóng bằng kiểm chứng.

## 3. Học lại đồ thị BART toàn cục trên 500-ep

- Protocol như các lần trước: `infer_causes_hte` của tác giả, 14 target. Thời gian học: **2726.4 s** (200-ep: 1026.8 s). Driver `scripts/run_graph_500ep.sh`, restart-safe theo từng target.
- **Số cạnh: 22** (DBN = 22, causal = 22), so với 24 cạnh ở 200-ep.

### 3.1 Nguyên nhân toàn cục của action node

| | 200-ep | 500-ep |
|---|---|---|
| Causes của action | `['action']` | `['timestep']` |
| Số nguyên nhân | 1 | **1** |

### 3.2 So sánh từng target (causes 500-ep vs 200-ep)

| Target | 500-ep | 200-ep | |
|---|---|---|---|
| base1 | [] | ['base1'] | khác |
| barrack1 | ['ranged2'] | ['barrack1', 'heavy2', 'timestep'] | khác |
| worker1 | ['worker1', 'base2', 'barrack2', 'heavy2'] | ['base1', 'worker1', 'base2', 'barrack2', 'heavy2'] | khác |
| light1 | ['heavy2', 'ranged2'] | ['barrack2', 'heavy2'] | khác |
| heavy1 | ['heavy1'] | ['ranged2'] | khác |
| ranged1 | ['heavy2', 'ranged2', 'timestep'] | ['timestep'] | khác |
| base2 | ['base2'] | ['base2', 'heavy2'] | khác |
| barrack2 | ['worker1', 'barrack2'] | ['barrack2'] | khác |
| worker2 | ['base2', 'worker2'] | ['base2'] | khác |
| light2 | [] | [] | giống |
| heavy2 | ['barrack1', 'base2', 'heavy2', 'timestep'] | ['base1', 'barrack1', 'ranged1', 'base2', 'heavy2'] | khác |
| ranged2 | ['ranged2'] | ['worker2'] | khác |
| timestep | ['base2'] | ['barrack2'] | khác |
| action | ['timestep'] | ['action'] | khác |

1/14 target giữ nguyên tập causes.

### 3.3 Độ ổn định của tập cạnh — Jaccard 0.353

- Cạnh chung: **12** / hợp: 34 → **Jaccard = 0.353**. Chỉ-mới (500-ep): 10 cạnh; chỉ-cũ (200-ep): 12 cạnh.
- Bối cảnh: refit cùng dữ liệu 200-ep cho Jaccard 1,000 (đồ thị tái lập được trên cùng dữ liệu), còn 100-ep → 200-ep cho 0,343 (hiệu ứng dữ liệu). Con số 500 vs 200 ở đây thuộc cùng loại so sánh dữ liệu-khác-nhau: nó đo độ nhạy của đồ thị theo lượng dữ liệu, không phải nhiễu refit.

## 4. Fidelity (G9) trên 500-ep

### 4.1 Theo protocol của paper (notebook mode)

| Construction | Candidates | Valid (notebook filter) | 200-ep |
|---|---|---|---|
| A (next-action. notebook-style) | 14.866 | **0 (0.0%)** | 0/5.832 |
| B (same-row state→action) | 16.665 | **0 (0.0%)** | 0/6.562 |

Valid set vẫn rỗng ở cả 2 construction — fidelity MicroRTS theo đúng protocol của paper vẫn không đo được ở 500 episode. Cơ chế như cũ: action chỉ có 1 nguyên nhân toàn cục nên không local treatment nào có >1 nguyên nhân ngoài chính action. **Tăng dữ liệu lên đúng protocol 500-ep của tác giả không giải quyết được G9** — vấn đề là cấu trúc, không phải cỡ mẫu (kết luận này nay đã kiểm chứng ở 100, 200 và 500 episode). Chi tiết: `results/fidelity_500ep_notebook.json`.

### 4.2 Fallback GROUP-DEFINED (nofilter, construction A)

**Đây KHÔNG phải metric của paper — chỉ là con số do nhóm tự định nghĩa, không được so với Table 1 của paper (86,0/85,9).**

| | 200-ep | 500-ep | Thay đổi |
|---|---|---|---|
| **BART acc / wF1** | 26,75% / 29,38% | **24,94% / 27,51%** | -1,81pp / -1,87pp |
| BART F1 macro | 13,57% | 10,66% | -2,91pp |
| n_test | 2333 | 5947 | — |
| DT acc / wF1 | 52,64% / 52,47% | 53,51% / 53,57% | — |
| LM acc / wF1 | 63,61% / 54,46% | 64,30% / 55,53% | — |
| Majority baseline | 63,27% | 64,02% | — |

Construction B (nofilter) và mọi chi tiết khác: `results/fidelity_500ep_nofilter.json`.

## 5. Cái gì đã tốt hơn so với trạng thái 200-ep, cái gì chưa

**Đã tốt hơn / đã đạt được:**
- Số episode nay đúng protocol 500-ep của tác giả cho các model đã train của họ (xác nhận qua email 30/11/2026), vượt cả mức 200 của paper §5.1.
- Checkpoint đã xác minh byte-identical với bản tác giả gửi — caveat provenance của MicroRTS đóng hẳn.
- Đồ thị học lại trên 25.158 transitions (22 cạnh. 14/14 target) và so sánh định lượng với đồ thị 200-ep (Jaccard 0.353).

**Chưa tốt hơn / vẫn chưa giải quyết được:**
- G9 vẫn không giải quyết được ở 500 episode: valid set theo protocol vẫn rỗng; fidelity MicroRTS theo đúng paper vẫn không đo được. Kết luận "cấu trúc, không phải cỡ mẫu" nay mạnh hơn vì đã kiểm chứng ở đúng cỡ dữ liệu của tác giả.
- Số 500-ep là số đo mới; số headline 200-ep trong báo cáo/slide giữ nguyên cho tới khi Triệu quyết định merge.

## 6. Đề xuất merge (chờ Triệu quyết — chưa merge gì)

- (a) Số episode MicroRTS: 200 → 500 (đúng protocol tác giả), kèm xác nhận checkpoint byte-identical.
- (b) Đồ thị 500-ep: 22 cạnh + bảng causes từng target (§3.2) + cảnh báo Jaccard 0.353 so với đồ thị 200-ep.
- (c) G9: valid set vẫn rỗng ở 500-ep; fallback GROUP-DEFINED A cập nhật theo §4.2 (ghi rõ nhãn GROUP-DEFINED, không so với Table 1).
- Không tuyên bố fidelity MicroRTS theo protocol đã đo được trừ khi §4.1 cho số và đã kiểm chứng độc lập.

## 7. File (tất cả trong `~/workspace/xrl-muc3-fixes/track-c-microrts/`)

- `results/microrts_merged_500ep.npz` + `merge_500ep_manifest.json`; `results/microrts_merged_500ep_dedup.npz` + `dedup_500ep_report.json`.
- `results/graph_500ep/microrts_graph.json` (+ `scm_hte.pkl`, `scaler_hte.pkl`, `strategy_states.npz`); checkpoints từng target `ckpt_500ep/target_*.json`.
- `results/fidelity_500ep_notebook.json`, `results/fidelity_500ep_nofilter.json`, `results/detcheck_500ep.json`.
- `batches/c5b00.npz` … `c5b59.npz` (60 batch, eps 202–501, seeds 1030–1089).
- `scripts/run_collection_500ep.sh`, `merge_500ep.py`, `run_graph_500ep.sh`, `compare_and_report_500ep.py`, `make_manifest_500ep.py`, `run_analysis_500ep.sh`, `watchdog_500ep.sh`.
- `logs/collection_500ep_progress.md`, `logs/watchdog_500ep.log`, `logs/analysis_500ep.log`, `logs/graph_500ep_driver.log`.
- Báo cáo này: `results/TRACK-C-REPORT-500EP.md` (các báo cáo lần 1–2 giữ nguyên, không ghi đè).
