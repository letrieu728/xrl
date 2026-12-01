# MicroRTS 200 episodes — BÁO CÁO (đúng ngân sách paper §5.1)

Ngày: 2026-11-22.
Phạm vi: gap G1 (số episode, paper §5.1: 200), G4 (dedup §4.1), G9 (fidelity MicroRTS).
Quy tắc: CPU-only, $0, không Modal; không ghi đè kết quả Mục 3 gốc.

## 0. Tóm tắt một dòng

200 episode đã đủ (paper §5.1) — nhưng **fidelity theo protocol của paper VẪN KHÔNG
đo được**: action vẫn chỉ có đúng 1 nguyên nhân toàn cục (chính `action` — label
action ở bước trước). Đồ thị 24 cạnh. Fidelity bị bỏ qua, không thay bằng số tự
định nghĩa.

## 1. Thu thập thêm episode (G1)

| | Đợt đầu (nhóm 2, 12/11) | +10 ep đo tốc độ | +90 ep tiếp nối | **Tổng 200-ep** |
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
  uniqueness); episode ID liên tục 2–201, không episode nào bị ghi đè.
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
- Thời gian học: **1.026,8 s (~17,1 phút)**. Driver
  `scripts/run_graph_200ep.sh` (09:20:12–09:38:36 UTC), restart-safe theo từng target.
- **Số cạnh: 24** (DBN = 24, causal = 24).

### 3.1 Nguyên nhân toàn cục của action node — CHỈ 1

Causes của action: `['action']` (label action ở bước trước) — đúng 1 nguyên nhân.
Action target: n_rows 5.832 (cặp transition liên tiếp, cả 2 đều có n_valid>0),
nonzero 2.119. Vì chỉ có 1 nguyên nhân toàn cục, cơ chế làm rỗng tập valid ở §4
không thay đổi.

### 3.2 Tập causes từng target (200-ep)

| Target | Causes 200-ep |
|---|---|
| base1 | [base1] |
| barrack1 | [barrack1, heavy2, timestep] |
| barrack2 | [barrack2] |
| base2 | [base2, heavy2] |
| heavy1 | [ranged2] |
| heavy2 | [barrack1, base1, base2, heavy2, ranged1] |
| light1 | [barrack2, heavy2] |
| light2 | [] (constant) |
| ranged1 | [timestep] |
| ranged2 | [worker2] |
| timestep | [barrack2] |
| worker1 | [barrack2, base1, base2, heavy2, worker1] |
| worker2 | [base2] |
| action | [action] |

### 3.3 Độ ổn định của tập cạnh — refit trên cùng dữ liệu giống hệt

- Đã chạy thêm **refit lần 2 trên cùng dữ liệu 200-ep**
  (`results/graph_200ep_refit2/`, 1.036,5 s, xong 2026-11-22 10:27:34 UTC).
  **Kết quả: refit 2 giống hệt refit 1** — cả 14 tập causes từng target giống nhau,
  tập cạnh DBN giống nhau 24/24, **Jaccard refit1–refit2 = 1,000**; action vẫn
  `['action']` ở cả 2 lần. Tức là việc học đồ thị **tái lập được trên cùng dữ liệu**
  (dù `infer_causes_hte` dùng `train_test_split` không seed — thực nghiệm 2 lần
  cho cùng kết quả).

## 4. Fidelity (G9) — valid set VẪN RỖNG

### 4.1 Theo protocol của paper (notebook mode) — KHÔNG ĐO ĐƯỢC

| Construction | Candidates | Valid (notebook filter) | Kết quả |
|---|---|---|---|
| A (next-action, notebook-style) | 5.832 | **0 (0,0%)** | ABORT — không đủ dòng cho split 60/40 |
| B (same-row state→action) | 6.562 | **0 (0,0%)** | ABORT — không đủ dòng cho split 60/40 |

Cơ chế như cũ (đã chẩn đoán ở G9): action chỉ có 1 nguyên nhân toàn cục nên không
local treatment nào có >1 nguyên nhân → bộ lọc valid-mask của notebook cho 0 dòng.
**Gấp đôi dữ liệu không giải quyết được G9** — vấn đề là cấu trúc, không phải cỡ mẫu.
Fidelity bị bỏ qua, không thay bằng số tự định nghĩa.
Chi tiết: `results/fidelity_200ep_notebook.json`.

## 5. Cái gì đã đạt được, cái gì chưa

**Đã đạt được:**
- Số episode nay đúng paper §5.1 (200) — G1 đóng về mặt số lượng.
- G4 đóng bằng kiểm chứng trên 200-ep: dedup 0 dòng, file dedup byte-identical.
- Đồ thị học lại trên 10.001 transitions (24 cạnh, 14/14 target ok, 0 lỗi infra);
  refit trên cùng dữ liệu cho tập cạnh giống hệt (Jaccard 1,000).

**Vẫn chưa giải quyết được:**
- G9 KHÔNG giải quyết được: tập valid theo protocol vẫn rỗng (0/5.832 và 0/6.562);
  fidelity MicroRTS theo đúng paper vẫn không đo được — bỏ qua.
- Action vẫn chỉ có 1 nguyên nhân toàn cục.
- Không có bằng chứng nào để so sánh với Table 1 của paper (86,0/85,9) —
  con số đó vẫn ngoài tầm đo của nhóm với dữ liệu hiện có.

## 6. File

Trong repo (`muc3/microrts/results/`):

- `merge_200ep_manifest.json` (file gộp 10.001 transitions, ep 2–201; SHA-256 `bbbcd7ef…f2f7d3c8`)
- `dedup_200ep_report.json`
- `graph_200ep/microrts_graph.json`, `graph_200ep_refit2/microrts_graph.json` (refit lần 2, cùng dữ liệu — tập cạnh giống hệt refit 1, Jaccard 1,000)
- `fidelity_200ep_notebook.json`
- `SHA256SUMS_200ep_manifest.json` — sha256 của các file dữ liệu + provenance (checkpoint SHA-256 `ad21e903…60db`, Python 3.12.3, R dbarts 0.9.34, kế hoạch episode/seed)
- Báo cáo này: `BAO-CAO-MICRORTS-200EP.md`

Bằng chứng đầy đủ (file .npz gộp + dedup, SCM/scaler, checkpoint từng
target, 18 batch, script, log) nằm ở thư mục làm việc cục bộ của nhóm.
