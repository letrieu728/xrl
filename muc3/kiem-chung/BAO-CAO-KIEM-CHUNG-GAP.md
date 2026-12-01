# Báo cáo kiểm chứng các gap còn lại — Mục 3 CausalXRL

Ngày: 2026-11-22; cập nhật trạng thái 2026-12-01. CPU-only, $0, không
Modal, không API trả phí. Không ghi đè file Mục 3 gốc. Tài liệu này chỉ
giữ các **kiểm chứng protocol của tác giả** (gap nào đã đóng bằng kiểm
chứng, gap nào bỏ qua theo đúng protocol, gap nào không làm được).

## 1. G6 — Kiểm tra split của LunarLander: KHÔNG CÓ GAP ✅

Notebook tác giả `cxrl/jupyter/eval/eval_fidelity_Lunar Lander.ipynb`, cell 15
(chia sau bộ lọc valid ở cell 11–13, giống nhóm):

```python
X_train, X_test, y_train, y_test = train_test_split(
    features_t, action_tp1, test_size=0.4, random_state=10,
    stratify=action_tp1 if len(np.unique(action_tp1)) > 1 else None)
```

Nhóm (`muc3/scripts/lunarlander_fidelity_action_scores.py::split_indices`):

```python
train, test = train_test_split(
    np.arange(len(valid_indices)), test_size=0.4, random_state=10,
    stratify=valid_labels if len(np.unique(valid_labels)) > 1 else None)
```

Khớp hoàn toàn: test_size 0.4, random_state 10, stratified trên nhãn action
của các dòng valid. Gap split của CartPole (notebook KHÔNG stratify vs nhóm
stratified — đã sửa bằng lần chạy lại 92,86%/92,70% trong `muc3/cartpole/`)
KHÔNG tồn tại ở LunarLander vì notebook LunarLander có stratify. Không cần
chạy lại. Chi tiết: `g6_lunarlander_split_check.md`.

## 2. Re-check G10 / G13 / G15: đã đóng, xác nhận lại ✅

- **G10 (Table 1 Efficiency):** timer của tác giả là simulated-cost timer
  trong notebook, không phải wall-clock đo được — số Efficiency của Table 1
  **không tái lập được** và không so được với wall-clock của nhóm. Không còn
  gì để làm (đã ghi trong audit).
- **G13 (valid-mask):** `muc3/scripts/cartpole_bart_fidelity.py` dòng 27–39 có
  lọc per-row (valid = các dòng có >1 local cause ngoài action; valid
  6.114/6.114) — đúng protocol notebook. Không phải gap.
- **G15 (baselines):** baseline LR/DT của CartPole và LunarLander đã được
  tính lại theo đúng protocol notebook trong lần chạy Mục 3 gốc (xem
  `muc3/results/baselines_recomputed.md`). Không cần fix.

## 3. Không đuổi theo (giới hạn protocol)

- Expert study (§6, 8 chuyên gia): sinh viên không làm được.
- PongDuel/MicroRTS fidelity: tập valid theo protocol rỗng (xem §4) — bỏ
  qua, không thay bằng số tự định nghĩa.

## 4. Trạng thái gap toàn audit (tính đến 01/12/2026)

| Gap | Trạng thái |
|---|---|
| G1 episode (LL 30→200, MicroRTS 200/500) | **Đóng.** LunarLander chạy lại ở 200 ep (§5.1) — xem `muc3/lunarlander/`. MicroRTS thu đủ 200 ep theo paper (10.001 transition) và mở rộng 500 ep theo email tác giả 30/11/2026 (25.158 transition) — xem `muc3/microrts/`. |
| G2 seed/run | Đóng ở phần tái lập: số chính dùng seed 99 như lần chạy gốc; CartPole chạy lại trên split notebook (G6) đã verify. |
| G3 policy (trained agent) | Không làm — ngoài phạm vi tái lập (xem ghi chú policy trong SO-SANH). |
| G4 dedup | **Đóng bằng kiểm chứng:** dedup §4.1 loại 0 hàng ở cả 200-ep và 500-ep MicroRTS. |
| G5 timestep | Không thuộc protocol của tác giả — không đưa vào số liệu. |
| G6 split | CartPole sửa xong (chạy lại 92,86%/92,70%); LunarLander không có gap (§1). |
| G7 lệch LL vs paper | Sau lần chạy 200 ep: 83,11%/82,69% vs paper 88,7%/86,6% (lệch −3,91pp wF1, nguyên nhân chưa xác định). |
| G8 PongDuel fidelity | **Bỏ qua theo protocol:** tập valid theo bộ lọc notebook rỗng (0/74.444; phân bố valid-cause 59.050/15.394/0) — fidelity không đo được, không thay số. Đồ thị 53 cạnh + nguyên nhân action [agent1_row] giữ làm số chính. |
| G9 MicroRTS fidelity | **Bỏ qua theo protocol:** tập valid vẫn rỗng ở cả 200 ep (A 0/5.832, B 0/6.562) và 500 ep (A 0/14.866, B 0/16.665) — vấn đề cấu trúc (action chỉ có 1 nguyên nhân toàn cục), không phải cỡ mẫu. |
| G10 Table 1 Efficiency | KHÔNG FIX ĐƯỢC (timer simulated của tác giả). |
| G11 BART hyperparams | Không phải gap (paper im lặng, repo có default). |
| G12 expert study | KHÔNG LÀM ĐƯỢC. |
| G13 valid-mask | Không phải gap (đã kiểm tra). |
| G14 phiên bản env | Không kiểm chứng được với paper (ghi chú). |
| G15 baselines | Đóng từ lần chạy gốc, xác nhận lại ở §2. |

## 5. Cập nhật 01/12/2026 (MicroRTS 500 episode)

- **G1 (MicroRTS episode): đã đóng ở 500 episode.** Đợt 200 episode
  (10.001 transition) và đợt mở rộng 500 episode (25.158 transition,
  01/12/2026). Tác giả xác nhận qua email 30/11/2026 protocol của các
  model đã train của họ là chạy agent 500 episode và ghi các strategy
  state duy nhất; checkpoint `agent-3.pt` nhóm dùng đã xác minh trùng
  byte với bản tác giả gửi (SHA-256 `ad21e903…60db`, kiểm chứng
  01/12/2026).
- **G9 (MicroRTS fidelity): vẫn mở về mặt cấu trúc, không còn là "chờ
  dữ liệu".** Ở 500 episode, tập valid theo protocol notebook vẫn rỗng
  (0/14.866 construction A, 0/16.665 construction B; action chỉ có 1
  nguyên nhân toàn cục `timestep`). Đồ thị 500-ep: 22 cạnh (200-ep: 24
  cạnh), Jaccard 0,353; dedup loại 0 dòng. Chi tiết:
  `muc3/microrts/results/BAO-CAO-MICRORTS-500EP.md` (200-ep:
  `BAO-CAO-MICRORTS-200EP.md`).

## 6. File giao (trong repo)

- `BAO-CAO-KIEM-CHUNG-GAP.md` — file này.
- `g6_lunarlander_split_check.md` — kiểm chứng split LunarLander (§1).

Bằng chứng đầy đủ (script, log) nằm ở thư mục làm việc cục bộ của nhóm.
