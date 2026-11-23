# Track C — MicroRTS 200 episodes: BÁO CÁO CUỐI (tiếp nối)

Ngày: 2026-11-22. Tác giả: subagent Track C (tiếp nối).
Phạm vi: gap G1 (số episode, paper §5.1: 200), G4 (dedup §4.1), G9 (fidelity MicroRTS).
Quy tắc: CPU-only, $0, không Modal; KHÔNG ghi đè kết quả Mục 3 gốc; KHÔNG viết
vào báo cáo/deck/trang project/repo/Drive — báo cáo trước, Triệu quyết định merge.

## 0. Tóm tắt một dòng

200 episode đã đủ (paper §5.1) — nhưng **fidelity theo protocol của paper VẪN KHÔNG
đo được**: action vẫn chỉ có đúng 1 nguyên nhân toàn cục (đổi từ `heavy2` sang chính
`action` — label action ở bước trước). Đồ thị 24 cạnh (cũ 23), nhưng tập cạnh thay
đổi mạnh so với đồ thị 100-ep (Jaccard 0,343) — xem §3.3 về nhiễu refit.
Fallback GROUP-DEFINED (nofilter, construction A): BART 26,75% / 29,38% wF1
(cũ 25,15% / 27,62%) — vẫn thua xa majority baseline 63,27%.

## 1. Thu thập thêm episode (G1)

| | 100-ep gốc (nhóm 2, 12/11) | +10 ep đo tốc độ | +90 ep tiếp nối | **Tổng 200-ep** |
|---|---|---|---|---|
| Episode | 2–101 | 102–111 | 112–201 | **2–201** |
| Seed | 5, 1001–1009 | 1010–1011 | 1012–1029 | — |
| Transitions | 4.924 | 480 | 4.597 | **10.001** |
| Checkpoint | agent-3.pt (SHA-256 `ad21e903…60db`, đã xác minh lại lúc chạy) | | | |

- Protocol giữ nguyên: map `maps/16x16/basesWorkers16x16.xml`, PPO `agent-3.pt` vs
  CoacAI, `max_steps=4000`, script rollout của nhóm không đổi
  (`microrts_rollout_actions.py`).
- Driver resume-safe: 18 batch × 5 episode (c2b00–c2b17), mỗi batch 1 process riêng,
  tự bỏ qua batch đã xong khi chạy lại, thử lại 1 lần nếu lỗi rồi đi tiếp.
- Wall-clock 90 episode mới: **~6h20m** (2026-11-22 02:17 → 08:36:57 UTC), nhanh hơn
  nhiều so với ước tính 16,4h (máy về sau rảnh: batch cuối chỉ ~2–3 phút/batch,
  ~20–46 s/episode, so với ~589 s/episode lúc đo dưới tải). 4 lần VM restart (~mỗi
  2h), mỗi lần driver được chạy lại từ batch chưa xong — không mất batch nào đã lưu.
- Tính xác định đã kiểm chứng: chạy lại ep 112 sau restart cho đúng 43 transitions /
  981 env step như lần đầu (chỉ khác wall-time).
- **Không trùng lặp:** 10.001 dòng trong file gộp đều khác nhau (kiểm tra exact-row
  uniqueness) — 90 episode mới (4.597 transitions) không trùng với 5.404 transitions
  cũ; episode ID liên tục 2–201, không episode nào bị ghi đè.
- Phân bố label action (10.001 transitions): −1: 3.439, 0: 4.040, 1: 1.139, 2: 18,
  3: 3, 4: 1.359, 5: 3. (Nhãn −1 = không có action / step không ghi action.)

## 2. Dedup §4.1 (G4) — 0 dòng bị loại

Áp dụng trên dữ liệu 200-ep, cả 2 định nghĩa κ:

- κ đầy đủ 13 chiều (12 counts + timestep): **0 dòng bị loại**.
- κ 12 counts (không timestep): **0 dòng bị loại**.

File dedup `results/microrts_merged_200ep_dedup.npz` **byte-identical** với file gộp
(cùng SHA-256 `bbbcd7ef…f2f7d3c8`). Kết luận: cơ chế ghi của nhóm (chỉ ghi khi
state thay đổi) đã thỏa mãn κ(t−1) ≠ κ(t) — G4 được **đóng bằng kiểm chứng**, không
phải bằng thay đổi dữ liệu. Chi tiết: `results/dedup_200ep_report.json`.

## 3. Học lại đồ thị BART toàn cục trên 200-ep

- Protocol như lần chạy gốc: `infer_causes_hte` của tác giả, 14 target, 4 chains BART.
- Thời gian học: **1.026,8 s (~17,1 phút)** (100-ep: 498,3 s). Driver
  `scripts/run_graph_200ep.sh` (09:20:12–09:38:36 UTC), restart-safe theo từng target.
- **Số cạnh: 24** (DBN = 24, causal = 24), so với 23 cạnh ở 100-ep.

### 3.1 Nguyên nhân toàn cục của action node — VẪN CHỈ 1

| | 100-ep | 200-ep |
|---|---|---|
| Causes của action | `['heavy2']` | `['action']` (label action ở bước trước) |
| Số nguyên nhân | 1 | **1** |

Action target: n_rows 2.832 → 5.832 (cặp transition liên tiếp, cả 2 đều có n_valid>0),
nonzero 982 → 2.119. Nguyên nhân duy nhất ĐỔI từ `heavy2` sang chính `action`
(self-persistence) — nhưng số lượng không tăng, nên cơ chế làm rỗng valid set ở §4
không thay đổi.

### 3.2 So sánh từng target (causes mới vs cũ)

| Target | 200-ep | 100-ep | |
|---|---|---|---|
| base1 | [base1] | [base1] | giống |
| barrack1 | [barrack1, heavy2, timestep] | [base1, ranged2] | khác |
| barrack2 | [barrack2] | [barrack2, base2] | khác |
| base2 | [base2, heavy2] | [] | khác |
| heavy1 | [ranged2] | [ranged2] | giống |
| heavy2 | [barrack1, base1, base2, heavy2, ranged1] | [base2, heavy2, timestep, worker2] | khác |
| light1 | [barrack2, heavy2] | [] | khác |
| light2 | [] (constant) | [] | giống |
| ranged1 | [timestep] | [ranged1] | khác |
| ranged2 | [worker2] | [base2, ranged2, timestep] | khác |
| timestep | [barrack2] | [barrack2] | giống |
| worker1 | [barrack2, base1, base2, heavy2, worker1] | [barrack2, base1, base2, heavy2, worker1] | giống |
| worker2 | [base2] | [base2, worker1, worker2] | khác |
| action | [action] | [heavy2] | khác |

Chỉ 5/14 target giữ nguyên tập causes (base1, heavy1, light2, timestep, worker1).

### 3.3 Độ ổn định của tập cạnh — Jaccard 0,343 (THẤP)

- Cạnh chung: **12** / hợp: 35 → **Jaccard = 0,343**. Chỉ-mới: 12 cạnh;
  chỉ-cũ: 11 cạnh. Tổng số cạnh gần như không đổi (23 → 24) nhưng thành phần
  thay hơn một nửa.
- Diễn giải trung thực: gấp đôi dữ liệu KHÔNG làm đồ thị ổn định hơn. Một phần
  thay đổi là do dữ liệu mới, một phần là nhiễu refit — code của tác giả dùng
  `train_test_split` không seed trong `infer_causes_hte`, nên mỗi lần refit đều
  có thể cho tập cạnh khác nhau ngay trên cùng dữ liệu.
- Để tách 2 nguồn này, đã chạy thêm **refit lần 2 trên cùng dữ liệu 200-ep**
  (`ckpt_200ep_refit2/`, `results/graph_200ep_refit2/`, 1.036,5 s, xong
  2026-11-22 10:27:34 UTC — driver bị VM restart giết giữa chừng ở target worker1,
  đã chạy lại sau khi apt replay khôi phục R, bỏ qua 2 target đã xong).
  **Kết quả: refit 2 giống hệt refit 1** — cả 14 tập causes từng target giống nhau,
  tập cạnh DBN giống nhau 24/24, **Jaccard refit1–refit2 = 1,000**; action vẫn
  `['action']` ở cả 2 lần. Tức là việc học đồ thị **tái lập được trên cùng dữ liệu**
  (dù audit ghi `infer_causes_hte` dùng `train_test_split` không seed — thực nghiệm
  2 lần cho cùng kết quả). Hệ quả: sự khác biệt 100-ep → 200-ep (Jaccard 0,343)
  là **hiệu ứng của dữ liệu mới, không phải nhiễu refit**. Nói cách khác, đồ thị
  MicroRTS học được nhạy với lượng dữ liệu — gấp đôi dữ liệu làm thay hơn một nửa
  tập cạnh, dù tổng số cạnh gần như không đổi (23 → 24). Đây là phát hiện cần ghi
  rõ khi merge: không trích số cạnh 24 mà không kèm cảnh báo về độ nhạy dữ liệu.

## 4. Fidelity (G9) — valid set VẪN RỖNG

### 4.1 Theo protocol của paper (notebook mode) — KHÔNG ĐO ĐƯỢC

| Construction | Candidates | Valid (notebook filter) | Kết quả |
|---|---|---|---|
| A (next-action, notebook-style) | 5.832 | **0 (0,0%)** | ABORT — không đủ dòng cho split 60/40 |
| B (same-row state→action) | 6.562 | **0 (0,0%)** | ABORT — không đủ dòng cho split 60/40 |

Cơ chế như cũ (đã chẩn đoán ở G9): action chỉ có 1 nguyên nhân toàn cục nên không
local treatment nào có >1 nguyên nhân → bộ lọc valid-mask của notebook cho 0 dòng.
**Gấp đôi dữ liệu không giải quyết được G9** — vấn đề là cấu trúc, không phải cỡ mẫu.
Chi tiết: `results/fidelity_200ep_notebook.json`.

### 4.2 Fallback GROUP-DEFINED (nofilter, construction A — cùng định nghĩa §9.3)

**Đây KHÔNG phải metric của paper — chỉ là con số do nhóm tự định nghĩa để có cái
báo cáo, không được so với Table 1 của paper (86,0/85,9).**

| | 100-ep | 200-ep | Thay đổi |
|---|---|---|---|
| **BART acc / wF1** | 25,15% / 27,62% | **26,75% / 29,38%** | +1,60pp / +1,76pp |
| BART F1 macro | 10,57% | 13,57% | +3,00pp |
| n_test | 1.133 | 2.333 | ×2,06 |
| DT acc / wF1 | 52,07% / 52,02% | 52,64% / 52,47% | ~không đổi |
| LM acc / wF1 | 63,64% / 53,33% | 63,61% / 54,46% | ~không đổi |
| Majority baseline | 64,25% | 63,27% | ~không đổi |

- BART vẫn thua xa cả majority baseline (63,27%) — với chỉ 1 nguyên nhân duy nhất
  (label action trước đó), mô hình local không thể dự đoán action từ state; mức
  tăng +1,6pp là nhỏ và không thay đổi kết luận.
- Construction B: **không fit được BART** trên dữ liệu 200-ep (100-ep fit được
  30,86%/32,57%). Lý do: nguyên nhân duy nhất của action là col 13 (chính label
  action) — mà ở construction B col 13 là target, nên bị skip, 0 fit. DT/LM ở B
  vẫn chạy bình thường (DT 57,75%/57,65%; LM 64,84%/58,86%; majority 61,60%).
- Lưu ý kỹ thuật: lần chạy nofilter đầu tiên BART lỗi `dbarts not found` vì thiếu
  biến môi trường `R_LIBS`; đã chạy lại với `R_LIBS=/home/hatch/workspace/R-lib`
  và BART fit thành công (1/1 fit, 4,7 s). File cuối là lần chạy đã sửa.
- Chi tiết: `results/fidelity_200ep_nofilter.json`.

## 5. Cái gì đã tốt hơn so với trạng thái 100-ep, cái gì chưa

**Đã tốt hơn / đã đạt được:**
- Số episode nay đúng paper §5.1 (200 thay vì 100) — G1 đóng về mặt số lượng.
- G4 đóng bằng kiểm chứng trên cả 200-ep: dedup 0 dòng, file dedup byte-identical.
- Đồ thị học lại trên gấp đôi dữ liệu (24 cạnh, 14/14 target ok, 0 lỗi infra);
  action target có gấp đôi cặp transition (5.832 vs 2.832).
- Fallback GROUP-DEFINED nhích nhẹ (+1,6pp acc) trên mẫu test gấp đôi.

**Chưa tốt hơn / vẫn chưa giải quyết được:**
- G9 KHÔNG giải quyết được: valid set theo protocol vẫn rỗng (0/5.832 và 0/6.562);
  fidelity MicroRTS theo đúng paper vẫn không đo được.
- Đồ thị không ổn định: Jaccard 0,343 so với đồ thị 100-ep — 23→24 cạnh che giấu
  việc hơn một nửa tập cạnh đã thay đổi. Không nên trích 1 con số cạnh duy nhất
  mà không kèm cảnh báo này.
- Action vẫn chỉ có 1 nguyên nhân toàn cục; BART fallback vẫn thua majority baseline
  một khoảng lớn (26,75% vs 63,27%).
- Không có thêm bằng chứng nào để so sánh với Table 1 của paper (86,0/85,9) —
  con số đó vẫn ngoài tầm đo của nhóm với dữ liệu hiện có.

## 6. Đề xuất merge (chờ Triệu quyết — chưa merge gì)

Có thể merge (đã kiểm chứng, chỉ là cập nhật số liệu Mục 3):
- (a) Số episode MicroRTS: 100 → 200 (10.001 transitions), đúng paper §5.1.
- (b) Đồ thị mới: 24 cạnh + bảng causes từng target (§3.2) + cảnh báo Jaccard 0,343.
- (c) G4: dedup 0 dòng trên 200-ep (đóng gap bằng kiểm chứng).
- (d) G9: valid set vẫn rỗng trên 200-ep; fallback GROUP-DEFINED A 26,75%/29,38%
  (ghi rõ nhãn GROUP-DEFINED, không so với Table 1).

Không merge / không tuyên bố:
- Không tuyên bố fidelity MicroRTS theo protocol đã đo được (chưa đo được).
- Không dùng construction B làm số BART (không fit được trên 200-ep).
- Không trình bày đồ thị 24 cạnh như "ổn định hơn" — bằng chứng cho thấy ngược lại.

## 7. File (tất cả trong `~/workspace/xrl-muc3-fixes/track-c-microrts/`)

- `results/microrts_merged_200ep.npz` (10.001 transitions, ep 2–201) +
  `merge_200ep_manifest.json`; SHA-256 `bbbcd7ef…f2f7d3c8`.
- `results/microrts_merged_200ep_dedup.npz` (byte-identical với file gộp) +
  `dedup_200ep_report.json`.
- `results/graph_200ep/microrts_graph.json` (+ `scm_hte.pkl`, `scaler_hte.pkl`,
  `strategy_states.npz`); checkpoints từng target `ckpt_200ep/target_*.json`
  (14 target, 54 file).
- `results/graph_200ep_refit2/` + `ckpt_200ep_refit2/` (refit lần 2, cùng dữ liệu —
  tập cạnh giống hệt refit 1, Jaccard 1,000).
- `results/fidelity_200ep_notebook.json`, `results/fidelity_200ep_nofilter.json`.
- `results/SHA256SUMS_200ep_manifest.json` — sha256 của 107 file (batches, results,
  ckpt_200ep, ckpt_200ep_refit2, scripts, logs) + provenance (checkpoint SHA-256
  `ad21e903…60db`, Python 3.12.3, R dbarts 0.9.34, kế hoạch episode/seed).
  Lưu ý: entry sha256 của chính file manifest luôn trễ 1 thế hệ (file được ghi sau
  khi hash) — đó là giới hạn kỹ thuật, không phải lỗi dữ liệu.
- `batches/c2b00.npz` … `c2b17.npz` (18 batch, 4.597 transitions mới) +
  `batches/measure10a.npz`, `measure10b.npz`.
- `scripts/run_collection_200ep.sh`, `run_graph_200ep.sh`,
  `run_graph_200ep_refit2.sh`, `merge_200ep.py`, `make_deduped_merged.py`,
  `merge_graph_targets.py`, `microrts_fidelity.py`, `make_manifest.py` (đã sửa:
  thêm `ckpt_200ep` vào manifest + cập nhật episode_plan).
- `logs/NOTES.md` (nhật ký sự cố đầy đủ), `logs/collection_200ep_progress.md`,
  `logs/graph_200ep_driver.log`, `logs/graph_200ep_refit2_driver.log`.
- Báo cáo này: `results/TRACK-C-REPORT-200EP.md` (báo cáo lần 1:
  `results/TRACK-C-REPORT.md` giữ nguyên, không ghi đè).
