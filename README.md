# CausalXRL — Tái hiện thực nghiệm và mở rộng

Tiểu luận môn **Cơ sở Khoa học Hệ thống Thông tin (CSCHTTT, INT3201_1)**,
Trường Đại học Công nghệ — Đại học Quốc gia Hà Nội.
Nhóm 19: **Lê Quốc Triệu** (MSSV 24022750) và **Nguyễn Sỹ Việt**.

Bài báo được tái hiện: **CausalXRL: Explainable Reinforcement Learning
through Causal Graph Reasoning** — Yanming Zhang, Eric Papenhausen, Klaus
Mueller (Stony Brook University), arXiv:2610.42028v1, ICML 2026.
Repo gốc của tác giả: <https://github.com/yanmluk/causal-xrl> (commit
`ae9096ea3065cd2ac6ee4f5fdcbc7fb6a9504162`, giấy phép MIT).

Repo này chứa công việc của nhóm: phân tích bài báo và mã nguồn
của tác giả và thực nghiệm tái hiện (Mục 3). Hướng mở rộng cũ
(Mục 4) đã được gỡ khỏi repo ngày 16/11/2026 theo quyết định đổi hướng
của nhóm; toàn bộ nội dung cũ còn trong lịch sử git. Hướng mở rộng mới
đang lên kế hoạch, chưa có kết quả (xem mục "Hướng mở rộng mới" dưới
đây). Mọi số liệu đều là số nhóm chạy thật, có log, CSV hoặc JSON kèm
theo trong repo này hoặc trong thư mục Drive liên kết dưới đây. Số của
tác giả luôn được ghi rõ nguồn và chỉ dùng để đối chiếu.

## Hướng dẫn đọc nhanh (dành cho thầy)

1. **File này (README)** — tóm tắt toàn bộ công việc, kết quả chính và
   hạn chế trong khoảng 10 phút đọc.
2. **`SO-SANH-TAC-GIA-VS-NHOM.md`** — bảng đối chiếu từng con số của tác
   giả với số của nhóm, kèm nguồn và caveat của mỗi số.
3. **`muc3/EXPERIMENT_REPORT.md`** — báo cáo đầy đủ của Mục 3 (tái hiện
   evaluation-only trên 3 môi trường gym, bằng BART thật).
4. **`muc3/microRTS-thu-nghiem.md`** và
   **`muc3/counterfactual-thu-nghiem.md`** — hai báo cáo chuyên sâu về
   MicroRTS/dashboard và về counterfactual.

Gói tổng hợp riêng để thầy đọc nhanh (thư giới thiệu, 9 báo cáo, số liệu,
hình ảnh, paper và bản dịch, các patch) nằm ở thư mục Drive
[CausalXRL - Tong hop cho thay doc](https://drive.google.com/drive/folders/12b-g_BVK9QP6xMs6oZ3gxNX5MJPi7pbk)
(riêng tư, chưa chia sẻ). Bản thuyết trình 15–20 phút: xem
`THUYET-TRINH.md`.

## Kết quả chính

| Hạng mục | Kết quả của nhóm | Đối chiếu |
|---|---|---|
| Tái hiện CartPole (BART thật, seed 99) | 91,62% / F1 91,50%; đa seed (n=4): 91,69% ± 0,15pp / 91,62% ± 0,11pp; split đúng protocol notebook: 92,86% / 92,70% | Paper 91,4% / 91,6% — gần như khớp |
| Tái hiện LunarLander (BART thật, seed 99) | **200 episode: 83,11% / weighted-F1 82,69%** (30-ep gốc: 82,80% / 81,52%; đa seed 30-ep: 83,58% ± 1,36pp / 82,86% ± 1,30pp) | Paper 88,7% / 86,6% — thấp hơn 5,59 / 3,91 điểm % (trước: 5,90 / 5,08) |
| Tái hiện PongDuel | **92,51% / weighted-F1 92,47% / macro-F1 84,10% (GROUP-DEFINED, n_test=29.778)** | Fidelity theo protocol paper **không đo được** (tập valid rỗng về mặt cấu trúc); số GROUP-DEFINED **không so** với Table 1 |
| MicroRTS-Lite | Chạy thật **200 episode / 10.001 transition**, đồ thị **24 cạnh**, dashboard 9 lượt kiểm tra trên 7 route đều 200 | Fidelity theo đúng protocol **không đo được** (tập valid vẫn rỗng); fallback GROUP-DEFINED BART 26,75% / 29,38%, thua majority 63,27% |
| Counterfactual (DiCE) | 25/25 (heuristic) kiểm chứng lật đúng action | Code gốc của tác giả không chạy được, nhóm đã sửa |
| Nghiên cứu chuyên gia (expert study) | **Không làm** | Ngoài khả năng của sinh viên (xem "Hạn chế") |

Hai điểm đáng chú ý nhất:

1. **CartPole tái hiện gần như khớp paper**, và như paper, Decision Tree
   thắng BART (93,83% so với 91,62%) — đó là kết quả của tác giả, không
   phải lỗi của nhóm.
2. **Thời gian học cấu trúc trong Table 1 của paper là timer mô phỏng**,
   không phải wall-clock BART thật — nhóm phát hiện điều này khi đọc
   notebook `eval_time_*` của tác giả, đo wall-clock thật và ghi rõ hai
   cách đo không so trực tiếp được.

## Bổ sung Mục 3 — Tracks A–G (21–23/11/2026, merge 23/11/2026)

Sau rà soát audit 15 gap (G1–G15), nhóm chạy thêm 7 track bổ sung,
CPU-only, $0, không ghi đè file Mục 3 gốc. Số chốt dưới đây thay thế/bổ
sung số seed-99 gốc ở những chỗ ghi rõ; mọi số đều đọc từ file JSON/log
trong `muc3/track-*/`.

| Track | Kết quả chốt | Nhãn |
|---|---|---|
| A — Đa seed BART (G2) | CartPole 91,69% ± 0,15pp acc / 91,62% ± 0,11pp F1 (n=4); LunarLander 83,58% ± 1,36pp / 82,86% ± 1,30pp wF1 (n=4) | Số chính seed 99 giữ nguyên; mean ± std làm khoảng tin cậy |
| A — CartPole split fix (G6) | BART 92,86% / 92,70% trên split không phân tầng của notebook, chung test rows với baseline (LR 90,64% / DT 95,45%) | Số đúng protocol notebook; **không** ghi "+1,24pp nhờ đổi split" |
| A — Timing 5 lần (G10) | PC/FCI/GES wall-clock, không so với Table 1 | Xem `muc3/track-a-multiseed/summary/track_a_summary.json` |
| B — LunarLander 200 ep (G1+G7) | 83,11% / wF1 82,69% / macro-F1 72,80%; đồ thị 56 cạnh; gap wF1 còn −3,91pp (trước −5,08pp) | Caveat: 30-ep chạy lại trên Linux cho 7.005 transitions (gốc Windows 7.382) — Box2D khác nền tảng |
| C — MicroRTS 200 ep (G1+G4+G9) | 200 ep / 10.001 transitions; đồ thị 24 cạnh (Jaccard 0,343 so với đồ thị 100-ep); dedup 0 dòng; valid set **vẫn rỗng**; fallback GROUP-DEFINED 26,75% / 29,38% | Không so fallback với Table 1; không trình bày 24 cạnh như "ổn định hơn" |
| D — PongDuel (G8+G9) | Protocol paper **không đo được**: 59.050 dòng 0 local cause / 15.394 dòng đúng 1 / 0 dòng >1; GROUP-DEFINED 92,51% / 92,47% / 84,10% (n_test=29.778; seed 42: 92,22% / 92,18% / 83,94%); #Rep=12 đã giải thích | Số GROUP-DEFINED không so với Table 1; số notebook-literal 47,45% chỉ là chú thích |
| D — PongDuel seed 2 (G2) | 53 vs 52 cạnh, Jaccard 0,810, 14/21 target giống hệt, action `[agent1_row]` giống hệt — kết luận NO-GO đứng vững | Xem `muc3/track-f-remaining-gaps/results/pongduel-seed2/comparison_vs_stored.md` |
| E — Agent đã train (G3) | **ÂM TÍNH:** DQN CartPole 76,87% / 76,60%; LunarLander 65,31% / wF1 59,22% / macro 45,72%; gap LL rộng ra −27,38pp — "agent đã train đóng gap" **BỊ BÁC BỎ** | Chỉ ghi là phát hiện âm tính, không phải tái hiện; Triệu dừng Track E 22/11 |
| F — Gap còn lại | G6-LunarLander **không có gap**; G5 timestep chỉ là diagnostic (cả CartPole lẫn LunarLander); G10/G13/G15 xác nhận đã đóng | Xem `muc3/track-f-remaining-gaps/GAPS-CLOSURE-REPORT.md` |
| G — ATE + trọng số cạnh | ATE LunarLander: fresh 46/40/34 cạnh (90/95/99%), Jaccard vs HTE ~0,54–0,59; CartPole: 10/13 cạnh đã lưu ổn định, 2 cạnh refit-only fragile, cạnh ổn định yếu nhất 0,0186 | **Diagnostic only** — không đổi số headline nào |

Chi tiết từng track: `muc3/track-a-multiseed/README.md`,
`muc3/track-b-lunarlander-200ep/TRACK-B-REPORT.md`,
`muc3/track-c-microrts/results/TRACK-C-REPORT-200EP.md`,
`muc3/track-d2-pongduel-measure/MERGE-NOTE.md`,
`muc3/track-e-trained-agent/REPORT.md`,
`muc3/track-f-remaining-gaps/GAPS-CLOSURE-REPORT.md`,
`muc3/track-g-ate-edgeweights/REPORT.md`.

## Bài báo nói gì (tóm tắt)

Học tăng cường (RL) train được agent rất giỏi nhưng là "hộp đen": không
biết vì sao nó chọn hành động đó. CausalXRL giải thích hành vi của agent
RL bằng **đồ thị nhân quả (causal graph)** giữa các biểu diễn chiến lược
mà con người hiểu được, thay vì gắn cạnh nhân quả vào action đơn lẻ như
AIM trước đây.

Phương pháp 3 bước của tác giả (§4, Fig. 1):

1. **Trích biểu diễn hiểu được** — từ trạng thái thô lấy ra các đặc trưng
   chiến lược (ví dụ trong MicroRTS: số unit từng loại, tài nguyên).
2. **Học đồ thị nhân quả toàn cục** — chạy agent 200 episode, lưu
   transition vào replay buffer, dùng BART (R package `dbarts`) ước lượng
   ATE / HTE (CATE) cho từng biến; biến nào có khoảng tin cậy 95% không
   chứa 0 thì là nguyên nhân (Algorithm 1).
3. **Mô hình local + phản thực** — với một trạng thái cụ thể, xác định
   nguyên nhân local, dự đoán hành động tiếp theo có trọng số theo |ITE|,
   và dùng DiCE sinh counterfactual (Algorithm 2).

Kết quả của tác giả (Table 1, arXiv:2610.42028v1 — **số của tác giả, chỉ
để đối chiếu**):

| Môi trường | CausalXRL Acc / F1 | DT Acc | Thời gian học cấu trúc |
|---|---|---|---|
| CartPole | 91,4% / 91,6% | 94,1% | 0,1s (PC 1,7s) |
| LunarLander | 88,7% / 86,6% | 85,1% | 0,3s (PC 12,6s) |
| PongDuel | 90,2% / 90,7% | 88,3% | 0,5s (PC 23,2s) |
| MicroRTS-Lite | 86,0% / 85,9% | 80,3% | 0,5s (PC 20,9s) |

Lưu ý trung thực: ở CartPole, CausalXRL **thua Decision Tree** (91,4% so
với 94,1%) — tác giả thừa nhận, chỉ nói là "competitive". Nghiên cứu
chuyên gia của paper chỉ có 8 người (bài dự đoán hành vi: 8/8 so với 4/8
khi đối chiếu với SHAP), tác giả tự ghi là bằng chứng khám phá, mẫu nhỏ.
F1 đa lớp của paper là **weighted-F1** (§5.2).

Tóm tắt đầy đủ: `docs/CausalXRL-Tom-tat-noi-dung.md`. Phân tích mã nguồn
của tác giả: `docs/CausalXRL-Phan-tich-ma-nguon.md`. Bản dịch tiếng Việt
toàn văn (28 trang, đủ 8/8 hình): thư mục Drive dưới đây.

## Nhóm đã làm gì (trình tự công việc)

1. **Đọc paper + phân tích mã nguồn tác giả** (10/11/2026): tóm tắt,
   phân tích code thật — phát hiện repo tác giả **không có code train
   RL** (policy trong notebook chỉ là heuristic viết tay), hàm
   `counterfactual()` không chạy được, phía MicroRTS import package cũ
   `stratvis` và thiếu checkpoint PPO.
2. **Mục 3 — Thực nghiệm của sinh viên, evaluation-only** (11–12/11):
   chạy CartPole (200 episode) → LunarLander (30 episode, theo notebook
   của tác giả) → PongDuel (200 episode), seed 99, CPU-only, BART thật
   qua R/dbarts. Xem `muc3/EXPERIMENT_REPORT.md`.
3. **Mục 4 — Mở rộng cũ** (11–15/11): train agent RL thật, so sánh XRL
   trained-vs-heuristic, ablation, sensitivity, counterfactual cho
   policy đã train, mô phỏng sửa đồ thị — **đã gỡ khỏi repo ngày
   16/11/2026** theo quyết định đổi hướng mở rộng; nội dung còn trong
   lịch sử git.
4. **Nhóm việc 1** (12/11): khôi phục weighted-F1 cho BART LunarLander
   (81,52%) từ checkpoint đã lưu, căn split baseline CartPole, vẽ đồ thị
   Mục 3 + case study local kiểu Fig. 4 của paper.
5. **Nhóm việc 2** (12/11): MicroRTS 100 episode + sửa dashboard, mở rộng
   counterfactual (6 query CartPole + 4 query LunarLander).
6. **Nhóm việc 3** (12/11): sửa xong route `/get_local_causal`; chẩn
   đoán fidelity MicroRTS tới cấp cơ chế.
7. **Rà soát đồng bộ toàn repo** (13/11): đối chiếu mọi con số lặp lại
   nhiều nơi với file JSON/log nguồn; sửa số PC/FCI MicroRTS trong bảng
   so sánh; viết lại README này.
8. **Đổi hướng mở rộng** (16/11/2026): nhóm quyết định bỏ hướng mở rộng
   cũ và gỡ toàn bộ nội dung của nó khỏi repo (còn trong lịch sử git).
   Hướng mở rộng mới đang lên kế hoạch, chưa có kết quả — xem mục
   "Hướng mở rộng mới" dưới đây.

Bảng đối chiếu đầy đủ mọi con số: `SO-SANH-TAC-GIA-VS-NHOM.md`.

## Kết quả chi tiết

### Mục 3 — Tái hiện evaluation-only (seed 99, BART thật, heuristic của tác giả)

Chi tiết + protocol: `muc3/EXPERIMENT_REPORT.md`. F1 so được với Table 1:
F1 nhị phân ở CartPole, weighted-F1 ở LunarLander/PongDuel.

| Môi trường | BART (nhóm) | Logistic Regression | Decision Tree |
|---|---|---|---|
| CartPole (200 ep, 6.115 trans) | 91,62% / F1 91,50% | 89,62% / 89,26% | 93,83% / 93,64% |
| LunarLander (30 ep, 7.382 trans) | 82,80% / weighted-F1 81,52% | 77,21% / 76,24% | 79,14% / 79,06% |
| PongDuel (200 ep, 74.445 trans) | 81,73% / macro-F1 19,51% (PROXY) | 81,79% / 81,38% | 96,21% / 96,21% |

- CartPole: tái hiện gần như khớp paper (+0,22 điểm % accuracy, −0,10
  điểm % F1). Như paper, Decision Tree thắng BART (93,83% so với
  91,62%). Cập nhật 23/11/2026: đa seed (n=4) 91,69% ± 0,15pp /
  91,62% ± 0,11pp; split đúng protocol notebook 92,86% / 92,70% —
  xem `muc3/track-a-multiseed/README.md`.
- LunarLander: weighted-F1 của BART là **81,52%**, khôi phục từ
  checkpoint điểm số đã lưu mà không chạy lại BART (tái tổng hợp cho
  accuracy/macro-F1 sai khác 0,0 so với số gốc) — so được thẳng với
  86,6% của paper (−5,08 điểm %). Macro-F1 64,10% giữ kèm để đối chiếu.
  Per-class F1: do_nothing 87,51%, fire_main 83,06%, fire_left 59,68%,
  fire_right chỉ 26,14%. Cập nhật 23/11/2026: chạy lại 200 episode cho
  **83,11% / 82,69%** (gap còn −3,91pp wF1) — xem
  `muc3/track-b-lunarlander-200ep/TRACK-B-REPORT.md`.
- **PongDuel: fidelity theo protocol paper không đo được** (tập valid
  rỗng về mặt cấu trúc — xem `muc3/track-d2-pongduel-measure/MERGE-NOTE.md`).
  Số báo cáo là **GROUP-DEFINED 92,51% / 92,47% / 84,10%** (n_test=29.778;
  seed 42: 92,22% / 92,18% / 83,94%), không so với 90,2%/90,7% của
  Table 1. Số PROXY cũ (hồi quy số làm tròn 0–8, 81,73%) giữ làm lịch sử
  trong file gốc. Tác giả không có notebook fidelity cho PongDuel;
  baseline PongDuel là chuyển thể theo mẫu CartPole/LunarLander.
- Baseline CartPole đã tính lại ngày 12/11 theo đúng protocol notebook
  fidelity của tác giả (xem `muc3/results/baselines_recomputed.md`);
  trên đúng test set của BART: LR 90,43%/90,22%, DT 95,42%/95,32% (xem
  `muc3/results/baselines_aligned.md`). File `metrics.json` cũ giữ
  nguyên làm lịch sử.
- Thời gian học cấu trúc BART (tổng các process riêng lẻ, wall-clock
  thật, **không so trực tiếp với paper** vì số của paper là timer mô
  phỏng — notebook `eval_time_*` của tác giả dùng dữ liệu ngẫu nhiên):
  CartPole 242,19s; LunarLander 1.086,40s; PongDuel 35.531,20s
  (~9,9 giờ).
- Đồ thị toàn cục đã học: CartPole 13 cạnh, LunarLander 44 cạnh,
  PongDuel 53 cạnh (đủ 21/21 target). Ảnh đồ thị + 1 case study local
  kiểu Fig. 4 của paper: thư mục Drive dưới đây (`muc3/results/`).

### MicroRTS-Lite — chạy tối thiểu thật, fidelity theo đúng protocol không đo được

Chi tiết: `muc3/microRTS-thu-nghiem.md`.

- Sửa **22 chỗ** import `stratvis` → `cxrl_microRTS` trong **8 file**;
  lấy được checkpoint PPO `agent-3.pt` công khai (SHA-256 `ad21e903…`,
  load strict OK, 5.433.185 tham số, **không đưa vào repo**).
- Env thật chạy được (JVM + PPO trả action hợp lệ). Dashboard Flask:
  `/get_board_state` → **200** (trả board thật),
  `/compute_global_causal` → **200** sau khi tự sinh thư mục `data/` từ
  dữ liệu 100 episode; `/get_local_causal` → **200** sau sửa ở nhóm 3
  (danh sách cột hard-code của tác giả không khớp scaler học từ dữ liệu
  thật; patch `muc3/dashboard-local-causal-fix.patch`). **9 lượt kiểm
  tra trên 7 route đều trả 200**, với điều kiện `R_LIBS` trỏ tới dbarts
  và gọi `/compute_global_causal` trước.
- Đồ thị toàn cục **24 cạnh** từ **200 episode / 10.001 transition** thật
  (1.026,8 giây học BART cho 13 lượt fit: 12 target state + target
  action; 100-ep gốc: 23 cạnh / 498,3 giây). Đồ thị 200-ep khác mạnh đồ
  thị 100-ep (Jaccard 0,343) — gấp đôi dữ liệu không làm đồ thị ổn định
  hơn; refit lần 2 trên cùng dữ liệu 200-ep cho đồ thị giống hệt lần 1
  (Jaccard 1,000) nên khác biệt là hiệu ứng dữ liệu mới, không phải nhiễu
  refit. Hiệu đính: đồ thị bước 3 ghi "10 episode / 537 transition"
  thực ra chỉ có 8 episode duy nhất (109 transition bị đếm trùng do seed
  ở cấp import).
- **Fidelity MicroRTS theo đúng protocol notebook thì không đo được —
  cả ở 200 episode** (tập valid vẫn rỗng: action chỉ có 1 cause toàn cục
  (100-ep: `heavy2`; 200-ep: chính `action`), không hàng nào có >1 cạnh
  local vào nút action). Nhóm 3 đã chẩn đoán tới cấp cơ chế: cờ local ⊆
  nguyên nhân toàn cục nên ngưỡng >1 cờ không thể đạt được về mặt toán
  học; 13/14 cột treatment có 0 cluster HTE có ý nghĩa; BART cho target
  `action` fit kém (R² = 0,107). Không nới ngưỡng, không sinh số fidelity
  mới. Bản không-lọc GROUP-DEFINED (ghi rõ là lệch protocol) trên
  200-ep cho BART **26,75% / 29,38% wF1** (construction A; construction B
  không fit được BART trên 200-ep), thua xa baseline đa số 63,27% — con
  số 86,0%/85,9% của paper không tái tạo được từ repo (paper không cho
  mã hóa action). Dedup §4.1 trên 200-ep: **0 dòng bị loại**.

### Counterfactual (DiCE) — code gốc không chạy được, nhóm sửa và chạy được

`XRL.counterfactual()` của tác giả không bao giờ chạy được (thiếu
`self.exp`, `self.state_features`, sai kiểu `self.pi`). Nhóm sửa tối
thiểu trên bản copy (patch ở `muc3/xrl-counterfactual-fix.patch`, patch
đa lớp ở `muc3/xrl-multiclass-fix.patch`) và chạy được đầu-cuối:
**CartPole 6 query, 9/9 counterfactual kiểm chứng lật đúng action bằng
policy gốc; LunarLander 4 query (4 action), 16/16 kiểm chứng lật** —
tổng **25/25**. Chi tiết: `muc3/counterfactual-thu-nghiem.md`.

Giới hạn chung: chưa thử PongDuel/MicroRTS; DiCE dùng phương pháp
`random`.

## Hướng mở rộng mới

Hướng mở rộng mới (đang lên kế hoạch, chưa có kết quả): Causal-Guided RL — đóng kín vòng lặp hành động → tự soi chiếu nhân quả → sửa sai, dùng đồ thị nhân quả ngay trong lúc train để cảnh báo/phạt quyết định tự hủy và thưởng cho chuỗi hành động dẫn tới kết quả tốt. Làm pilot nhỏ trước, đăng ký tiêu chí trước, báo cáo cả khi kết quả âm tính — theo bài học từ nhóm 4 (mô phỏng phẫu thuật đồ thị không đạt kiểm chứng), độ tin cậy của đồ thị phải được chứng minh, không được giả định.

## Hạn chế và việc chưa làm (ghi rõ, không giấu)

- **Nghiên cứu chuyên gia (expert study):** cần 8 chuyên gia RTS (>7
  năm, >1.000 giờ), IRB, chạy crossover với SHAP — ngoài khả năng của
  sinh viên trong phạm vi tiểu luận. Nhóm không làm và không thay bằng
  khảo sát bạn cùng lớp rồi ghi thành expert study.
- **Fidelity MicroRTS theo đúng protocol:** tập valid rỗng (xem trên);
  nhóm 3 đã chẩn đoán tới cấp cơ chế và xác nhận không sửa được bằng cấu
  hình. Dashboard thì **đã sửa xong** (9 lượt kiểm tra trên 7 route đều
  200).
- **PongDuel:** fidelity theo protocol paper không đo được (tập valid
  rỗng về mặt cấu trúc); số báo cáo là GROUP-DEFINED 92,51% / 92,47% /
  84,10%, không so với Table 1. **LunarLander** nay đã chạy 200 episode
  (83,11% / 82,69%), gap còn −3,91pp wF1; caveat Box2D Linux ≠ Windows
  xem `muc3/track-b-lunarlander-200ep/TRACK-B-REPORT.md` §1.
- **Counterfactual** chưa làm cho PongDuel/MicroRTS.
- Số BART dao động ±1–2 cạnh giữa các lần chạy (code gốc không đặt
  seed); không đọc chênh lệch 1–2 cạnh thành kết luận.

## Cấu trúc repo

```
XRL/
├── README.md                  # file này
├── LICENSE                    # MIT (cùng loại với repo tác giả)
├── THUYET-TRINH.md            # bản thông tin dùng trong thuyết trình (15–20 phút)
├── SO-SANH-TAC-GIA-VS-NHOM.md # bảng so sánh tất cả con số tác giả vs nhóm
├── docs/
│   ├── CausalXRL-Tom-tat-noi-dung.md   # tóm tắt paper + Table 1
│   ├── CausalXRL-Phan-tich-ma-nguon.md # phân tích code repo thật
│   ├── CausalXRL-KE-HOACH-CHAM-DIEM.md # kế hoạch chấm điểm (§0–§6, viết 11/11)
│   └── CausalXRL-MUC3-CODEX-HANDOFF.md # quy tắc giao việc làm Mục 3
└── muc3/                      # Mục 3 — Thực nghiệm của sinh viên
    ├── EXPERIMENT_REPORT.md   # báo cáo Mục 3 (đọc file này trước)
    ├── microRTS-thu-nghiem.md # báo cáo MicroRTS (200 ep, dashboard, fidelity)
    ├── counterfactual-thu-nghiem.md # báo cáo counterfactual heuristic (25/25 kiểm chứng lật)
    ├── counterfactual_*.json/.csv # kết quả counterfactual (heuristic/PD) + log chạy
    ├── dashboard-fix.patch    # patch sửa dashboard (nhóm 2)
    ├── dashboard-local-causal-fix.patch # patch sửa /get_local_causal (nhóm 3)
    ├── stratvis-fix.patch     # patch sửa import stratvis (bước 3)
    ├── xrl-counterfactual-fix.patch # patch sửa counterfactual (+ xrl-multiclass-fix.patch)
    ├── scripts/               # collect/metrics/BART fidelity + recompute + MicroRTS + counterfactual
    ├── notes/                 # lỗi đã gặp + cách fix, blocker
    ├── results/               # replay.npz + metrics.json + bart_fidelity.json từng môi trường;
                               # microrts/ (đồ thị, fidelity, chẩn đoán, dashboard);
                               # baselines_recomputed/aligned
    ├── track-a-multiseed/     # đa seed BART + split fix CartPole + timing 5 lần
    ├── track-b-lunarlander-200ep/ # LunarLander 200 episode
    ├── track-c-microrts/      # MicroRTS 200 episode (đồ thị 24 cạnh, fidelity)
    ├── track-d2-pongduel-measure/ # PongDuel: cơ chế valid rỗng + số GROUP-DEFINED
    ├── track-e-trained-agent/ # DQN đã train — kết quả ÂM TÍNH, chỉ ghi nhận
    ├── track-f-remaining-gaps/ # đóng G5/G6/G10/G13/G15 + so sánh PongDuel seed 2
    └── track-g-ate-edgeweights/ # ATE LunarLander + trọng số cạnh CartPole (diagnostic)
```

Hướng mở rộng cũ (Mục 4) đã gỡ khỏi repo ngày 16/11/2026; nội dung còn
trong lịch sử git.

File nhị phân (PDF, ảnh PNG, một số `.npz`) không nằm
trong repo này mà ở thư mục Drive dưới đây, vì connector GitHub chỉ push
được file text UTF-8.

## Cách chạy lại

### 1. Mục 3 — Tái hiện evaluation-only (cần R + dbarts)

```bash
# Cài R + dbarts trước (bước khó nhất; dùng rpy2 3.5.16 với R 4.3.3):
sudo apt install r-base-core r-base-dev default-jdk
# trong Python: pip install rpy2; trong R: install.packages("dbarts")
# Mỗi môi trường: collect → metrics (BART từng target) → fidelity, xem
# muc3/scripts/cartpole_*.py, lunarlander_*.py, pongduel_*.py
# Tính lại baseline theo protocol notebook (không cần BART):
python muc3/scripts/recompute_baselines_weighted_f1.py
```

**Lưu ý:** R/dbarts sống ngoài thư mục làm việc nên **VM restart hoặc
thay VM có thể xóa R + dbarts** — khôi phục bằng
`dpkg -i /var/cache/apt/archives/*.deb` rồi cài lại dbarts 0.9.34 từ
CRAN. Mọi kết quả đã lưu trong repo thì không mất.

### 2. MicroRTS + dashboard

Cần Java + Xvfb + checkpoint PPO (lấy bằng `muc3/scripts/fetch_agent3_range.py`,
không đưa checkpoint vào repo). Sửa import: `muc3/stratvis-fix.patch` (bước 3)
và `muc3/dashboard-fix.patch` (nhóm 2) + `muc3/dashboard-local-causal-fix.patch`
(nhóm 3). Quy trình đầy đủ + log: xem `muc3/microRTS-thu-nghiem.md` §10–§11.

### 3. Counterfactual

Áp patch lên bản copy repo tác giả (`muc3/xrl-counterfactual-fix.patch` +
`muc3/xrl-multiclass-fix.patch`), rồi chạy
`muc3/scripts/run_counterfactual_cartpole_multi.py` và
`muc3/scripts/run_counterfactual_lunarlander.py`. Chi tiết:
`muc3/counterfactual-thu-nghiem.md`.

## File nhị phân — thư mục Drive

Toàn bộ file nhị phân của repo nằm ở thư mục Drive
[XRL - file nhi phan](https://drive.google.com/drive/folders/1rK_Br_Kj3Dr-OZb8c5V2AgJeUW8bx_ea)
(cùng cấu trúc thư mục với repo): PDF paper gốc + bản dịch tiếng Việt
(`paper/`, `ban-dich/`); ảnh PNG đồ thị nhân quả (`muc3/results/`); file
dữ liệu `.npz` và SCM/scaler MicroRTS (`muc3/results/microrts/`).

Gói tổng hợp cho thầy đọc (thư giới thiệu + báo cáo + số liệu + hình ảnh
+ paper/bản dịch + patch): [CausalXRL - Tong hop cho thay doc](https://drive.google.com/drive/folders/12b-g_BVK9QP6xMs6oZ3gxNX5MJPi7pbk)
(riêng tư, chưa chia sẻ — việc chia sẻ do nhóm quyết định).

## Phạm vi trung thực — đọc trước khi trích số

- Số của **tác giả** (Table 1, 8 chuyên gia, MicroRTS-Lite) chỉ trích từ
  paper arXiv:2610.42028v1, ghi rõ nguồn. Nhóm **không** làm human study
  và **không** tái tạo được số fidelity MicroRTS 86,0%/85,9% của Table 1.
- Số của **nhóm** là số chạy thật, có log/CSV/checkpoint kèm theo. Số
  BART dao động ±1–2 cạnh giữa các lần chạy (BART không có seed trong
  code gốc).
- Repo tác giả **không train agent RL**; policy trong notebook của tác
  giả là heuristic viết tay — nhóm tái hiện đúng như vậy
  (evaluation-only, không huấn luyện RL).
- Baseline CartPole cũ trong `muc3/results/cartpole/metrics.json` đo
  task khác với notebook của tác giả (state_t → action_t) — đã sửa ngày
  12/11/2026, số chốt theo protocol notebook ở
  `muc3/EXPERIMENT_REPORT.md`; file `metrics.json` cũ giữ nguyên làm
  lịch sử.

## File đã bỏ qua khi đưa lên repo (và lý do)

- `repo-causal-xrl/` — bản copy repo tác giả, chỉ đọc; lấy từ
  https://github.com/yanmluk/causal-xrl (commit `ae9096e`).
- Log stdout dài — chỉ giữ log tóm tắt + CSV + JSON.
- Checkpoint PPO MicroRTS `agent-3.pt` — file nhị phân, không rõ quyền
  tái phân phối; lấy lại bằng script + SHA ghi trong
  `muc3/microRTS-thu-nghiem.md`.

## Lịch sử commit chính

Ngày 16/11/2026: nhóm quyết định bỏ hướng mở rộng cũ; toàn bộ nội dung
Mục 4 đã gỡ khỏi nhánh main (còn trong lịch sử git). Các dòng dưới đây
là lịch sử, giữ nguyên để đối chiếu.

Ngày 23/11/2026: merge Tracks A–G (bổ sung Mục 3, 21–23/11/2026) — xem
mục "Bổ sung Mục 3 — Tracks A–G" ở trên; commit này cập nhật README,
SO-SANH-TAC-GIA-VS-NHOM.md, THUYET-TRINH.md,
docs/CausalXRL-KE-HOACH-CHAM-DIEM.md và thêm `muc3/track-*/`.

- `060968c` — Initial commit (11/11/2026)
- `3986d74` — Tóm tắt, phân tích mã nguồn, kế hoạch, Mục 4 DQN + so sánh
  XRL + ablation (11/11)
- `9a0f344` — Mục 3: tái hiện evaluation-only 3 môi trường (12/11)
- `55109bf` / `cbcd492` — Sửa số transition PongDuel, ghi blocker
  CartPole đã giải quyết (12/11)
- `5406c94` — Mục 3: baseline đúng protocol notebook + weighted-F1
  (12/11)
- `c90a392` — Mục 4: ablation + sensitivity bằng BART thật (12/11)
- `c2fa6ca` — MicroRTS chạy được + sửa/chạy counterfactual (12/11)
- `585ffff` — Bảng so sánh tác giả vs nhóm + 3 biểu đồ (12/11)
- `2237c0f` — Nhóm 1: weighted-F1 BART LunarLander, căn split CartPole,
  đồ thị Mục 3 (12/11)
- `d798ed8` — Nhóm 2: MicroRTS 100 episode + dashboard, counterfactual
  mở rộng, DQN LunarLander + CartPole seed 1 (12/11)
- `ebd15c8` — Viết lại README mặt tiền + thêm LICENSE MIT (12/11)
- `f372a37` / `f906491` / `6a75818` / `45b1b79` — Sửa README trực tiếp
  trên web (làm rõ trạng thái repo, nội dung + định dạng, 12/11)
- `d105410` — Nhóm 3 (việc làm 12/11, đẩy lên 13/11): GES đủ 4 môi
  trường, sửa /get_local_causal, chẩn đoán fidelity MicroRTS, XRL
  LunarLander, DQN PongDuel âm tính + bỏ qua XRL PongDuel; cập nhật
  README/THUYET-TRINH/SO-SANH
- `7a3c64b` — README: thêm dòng lịch sử commit nhóm 3 (13/11)
- `f31b1bd` — Vẽ lại 3 biểu đồ so sánh: weighted-F1 LunarLander 81,52%,
  thêm cột GES (13/11)
- `dba9d9a` — Rà soát đồng bộ toàn repo: sửa số PC/FCI MicroRTS, sửa
  nhãn accuracy/weighted-F1 ở so sánh XRL LunarLander, viết lại README
  cho thầy đọc (13/11)
- `5449cd2` — Nhóm 4 (15/11): counterfactual cho policy đã train,
  sensitivity LunarLander + trọng số cạnh, mô phỏng sửa đồ thị (không
  kiểm chứng) — nội dung đã gỡ khỏi main ngày 16/11/2026, còn trong
  commit này

## Credits

- Bài báo và code gốc: Yanming Zhang, Eric Papenhausen, Klaus Mueller
  (Stony Brook University) — arXiv:2610.42028v1, repo
  https://github.com/yanmluk/causal-xrl (MIT).
- Thực hiện tái hiện: nhóm 19, môn CSCHTTT — Lê Quốc Triệu
  (MSSV 24022750) và Nguyễn Sỹ Việt.
- Giấy phép của repo này: MIT (xem `LICENSE`), cùng loại với repo tác
  giả.

