# So sánh tất cả con số: tác giả CausalXRL vs nhóm

Ngày lập: 12/11/2026. Cập nhật nhóm 1, 2 và 3: 12/11/2026; rà soát
đồng bộ toàn repo và sửa số PC/FCI MicroRTS: 13/11/2026; nhóm việc 4:
15/11/2026. File này chỉ giữ số Mục 3 (tái lập). **Cập nhật 23/11/2026: merge
Tracks A–G (21–23/11/2026) — xem §10; các bảng dưới đây đã cập nhật
số chốt mới, số gốc giữ kèm để đối chiếu. Cập nhật 01/12/2026: MicroRTS
mở rộng lên 500 episode (Track C vòng 3, đúng protocol 500-ep của tác
giả xác nhận qua email 30/11/2026) — số 500-ep là số chính, số 200-ep
giữ làm cột đối chiếu; checkpoint `agent-3.pt` đã xác minh trùng byte
với bản tác giả gửi.** Mọi số trong file này đều đọc từ nguồn gốc ghi ở
đầu mỗi mục — không bịa, không lấy số tác giả ghi thành số nhóm.
Số thập phân viết theo kiểu Việt Nam (dấu phẩy).

## Nguồn số liệu

| Bên | Nguồn |
|---|---|
| Tác giả | Paper arXiv:2610.42028v1 (17 trang): Table 1 tr. 8, §5.1–§5.2, §6 (expert study), Appendix D + Hình 8. PDF gốc: `paper/CausalXRL-2610.42028.pdf`. Repo: github.com/yanmluk/causal-xrl, commit `ae9096e`. |
| Nhóm — Mục 3 | `muc3/EXPERIMENT_REPORT.md` (đã sửa 12/11/2026, commit `5406c94`), `muc3/results/baselines_recomputed.json/.md`, `muc3/results/*/metrics.json`, `bart_fidelity.json`, `collection_metadata.json`, `replay.npz`, `muc3/microRTS-thu-nghiem.md`, `muc3/counterfactual-thu-nghiem.md`. Seed 99, Windows, BART thật (R/dbarts qua rpy2). **Bổ sung 21–23/11/2026 (Tracks A–G):** `muc3/track-a-multiseed/` (đa seed + split fix + timing 5 lần), `muc3/track-b-lunarlander-200ep/` (LunarLander 200 ep), `muc3/track-c-microrts/` (MicroRTS 200 ep + 500 ep), `muc3/track-d2-pongduel-measure/` (PongDuel GROUP-DEFINED), `muc3/track-f-remaining-gaps/` (G5/G6/G10/G13/G15 + PongDuel seed 2), `muc3/track-g-ate-edgeweights/` (ATE + trọng số cạnh, diagnostic). |

## Cách đọc — các nhãn caveat dùng trong toàn file

- **PROXY**: số đo bằng phương pháp thay thế, không tương đương paper.
- **KHÔNG SO ĐƯỢC**: hai số đo khác định nghĩa/cách đo, đặt cạnh nhau chỉ
  để thấy sự khác nhau, không được trừ nhau hay kết luận hơn/kém.
- **Không làm**: hạng mục nhóm chưa hề chạy — ghi rõ, không để trống.

---

## 1. Fidelity dự đoán hành vi — Table 1 của tác giả vs Mục 3 của nhóm

### 1.1. Số của tác giả (Table 1, tr. 8)

F1 đa lớp của tác giả là **weighted-F1** (§5.2: "average='weighted' if
multiclass"). #Rep = số biểu diễn (representations).

| Môi trường | #Rep | LM Acc / F1 (%) | DT Acc / F1 (%) | CausalXRL Acc / F1 (%) |
|---|---:|---:|---:|---:|
| CartPole | 4 | 88,5 / 90,0 | 94,1 / 94,6 | 91,4 / 91,6 |
| LunarLander | 8 | 81,3 / 80,2 | 85,1 / 84,7 | 88,7 / 86,6 |
| PongDuel | 12 | 81,5 / 81,1 | 88,3 / 88,4 | 90,2 / 90,7 |
| MicroRTS-Lite | 14 | 75,3 / 74,5 | 80,3 / 82,2 | 86,0 / 85,9 |

### 1.2. Số của nhóm — Mục 3 (đã sửa theo protocol notebook, BART không chạy lại)

| Môi trường | BART (CausalXRL) Acc / F1 | Logistic Regression Acc / F1 | Decision Tree Acc / F1 |
|---|---|---|---|
| CartPole (200 ep) | 91,62% / F1 nhị phân 91,50% | 89,62% / F1 nhị phân 89,26% (weighted 89,61%, macro 89,60%) | 93,83% / F1 nhị phân 93,64% (weighted 93,83%, macro 93,82%) |
| LunarLander (**200 ep**, 23/11/2026) | **83,11% / weighted-F1 82,69%** (macro-F1 72,80%; test n=20.056) | 77,88% / macro-F1 63,99% | 82,08% / macro-F1 70,41% |
| LunarLander (30 ep, gốc) | 82,80% / weighted-F1 **81,52%** (macro-F1 64,10%) — khôi phục đúng từ checkpoint điểm từng action (nhóm 1) | 77,21% / weighted-F1 76,24% (macro 59,91%) | 79,14% / weighted-F1 79,06% (macro 63,25%) |
| PongDuel (200 ep) | **GROUP-DEFINED 92,51% / weighted-F1 92,47% / macro-F1 84,10%** (n_test=29.778; seed 42: 92,22% / 92,18% / 83,94%) — **không so với Table 1**; fidelity theo protocol paper **không đo được** (tập valid rỗng, xem §1.4.4) | — (không có baseline theo metric group-defined) | — |
| PongDuel PROXY cũ (lịch sử) | 81,73% / macro-F1 19,51% (hồi quy số làm tròn 0–8) | 81,79% / weighted-F1 81,38% (macro 62,65%) | 96,21% / weighted-F1 96,21% (macro 90,21%) |
| MicroRTS-Lite | **Không đo được** (đã chẩn đoán tới cấp cơ chế ở nhóm 3, xem §6; không đối chiếu Table 1) — cả ở 500 episode đúng protocol của tác giả (Track C vòng 3, 01/12/2026): valid set vẫn rỗng (0/14.866 construction A, 0/16.665 construction B); fallback GROUP-DEFINED BART **24,94% / 27,51%** (200-ep: 26,75% / 29,38%) (không so Table 1) | **Không đo được** (cùng lý do) | **Không đo được** (cùng lý do) |

### 1.3. Chênh lệch so với Table 1 (chỉ tính khi so được)

| Môi trường | BART: chênh Acc | BART: chênh F1 | LR: chênh Acc / F1 | DT: chênh Acc / F1 |
|---|---|---|---|---|
| CartPole | +0,22 điểm % | −0,10 điểm % (F1 nhị phân) | +1,12 / −0,74 điểm % | −0,27 / −0,96 điểm % |
| LunarLander (200 ep) | **−5,59 điểm %** (trước: −5,90) | **−3,91 điểm %** (weighted vs weighted, so được) | −3,42 điểm % acc (200-ep) | −3,02 điểm % acc (200-ep) |
| LunarLander (30 ep, gốc) | −5,90 điểm % | **−5,08 điểm %** (weighted vs weighted, so được — nhóm 1) | −4,09 / −3,96 điểm % (weighted) | −5,96 / −5,64 điểm % (weighted) |
| PongDuel | **KHÔNG SO ĐƯỢC** (số nhóm là GROUP-DEFINED; số PROXY cũ cũng không so được) | **KHÔNG SO ĐƯỢC** | +0,29 / +0,28 điểm % (weighted, chuyển thể — theo số PROXY cũ) | +7,91 / +7,81 điểm % (weighted, chuyển thể — theo số PROXY cũ) |
| MicroRTS-Lite | Không đo được | Không đo được | Không đo được | Không đo được |

Con số chênh F1 LunarLander −22,50 điểm % từng báo trước đây đã **rút
lại**: nó so macro-F1 của nhóm với weighted-F1 của paper. **Cập nhật
nhóm 1:** weighted-F1 của BART LunarLander **đã khôi phục được đúng
81,52%** từ checkpoint điểm từng action đã lưu (theo từng class:
do_nothing 87,51%, fire_main 83,06%, fire_left 59,68%, fire_right
26,14%) — câu "không tính được" trước đây đã rút lại. Chênh F1 so với
paper: −5,08 điểm %.

### 1.4. Caveat của Mục 3 (đọc kèm bảng trên)

1. **Policy là heuristic viết tay, không phải agent đã train.** Paper
   §5.1 viết "execute trained RL agents for 200 episodes", nhưng repo
   tác giả không có code train RL nào — notebook chỉ có heuristic:
   CartPole luật tuyến tính, LunarLander PD controller, PongDuel
   strong/weak heuristic. Nhóm dùng đúng các policy này.
2. **LunarLander đã chạy 200 episode (23/11/2026, Track B)** — 50.141
   transition, 83,11% / wF1 82,69%, gap còn −3,91pp. Caveat: 30 episode
   đầu chạy lại trên Linux cho 7.005 transitions (bản gốc Windows: 7.382)
   — Box2D khác nền tảng nên số 200-ep trộn hiệu ứng dữ liệu mới +
   vật lý khác nền tảng + nhiễu BART.
3. **CartPole BART dùng split có phân tầng (stratified)** trong khi
   notebook dùng split không phân tầng — test rows của BART khác test
   rows của baseline tính lại. **Đã sửa 23/11/2026 (Track A, G6):**
   BART chạy lại trên split không phân tầng của notebook cho **92,86% /
   92,70%**, chung test rows với baseline (LR 90,64% / DT 95,45%) — đây
   là số đúng protocol notebook cho so sánh BART-vs-baseline. Độ nhạy
   với split có phân tầng (cùng test rows với BART): LR 90,43%, DT
   95,42% accuracy. **Không** ghi "+1,24pp nhờ đổi split" (delta trộn
   hiệu ứng split + nhiễu refit).
4. **PongDuel: số PROXY cũ đã thay bằng số GROUP-DEFINED (23/11/2026,
   Track D).** Fidelity theo protocol paper **không đo được**: trên toàn
   bộ 74.444 transition, 59.050 dòng có 0 local cause, 15.394 dòng có
   đúng 1, 0 dòng có >1 — tập valid rỗng về mặt cấu trúc (node action
   chỉ có 1 cha ngoài tự thân là cột 0). Số báo cáo là one-vs-rest BART
   **92,51% / 92,47% / 84,10%** (n_test=29.778; seed 42: 92,22% /
   92,18% / 83,94%), **không so với Table 1**. Chú thích: chạy đúng chữ
   code tác giả chỉ cho 47,45% / 31,35% wF1 (prior fallback phá tín hiệu
   khi local activity thưa). Số relaxed-valid 93,03% **không dùng**
   (không tin cậy). Số PROXY cũ (hồi quy số làm tròn 0–8, 81,73% /
   macro-F1 19,51%, 14.995 mẫu ứng viên local / test 5.998) giữ làm lịch
   sử. Tác giả không có notebook fidelity cho PongDuel nên baseline
   PongDuel là chuyển thể theo mẫu LunarLander. **Đa seed (Track F):**
   đồ thị seed 2 có 52 cạnh (stored 53), Jaccard 0,810, 14/21 target
   giống hệt, action `[agent1_row]` giống hệt — kết luận NO-GO đứng vững.
5. **Số baseline CartPole cũ đã thay thế** (LR 90,76%, DT 98,20% trong
   `metrics.json` cũ đo task khác: state_t → action_t). Số chốt là số
   ở §1.2. File `metrics.json` cũ giữ nguyên làm lịch sử.
6. **Mask valid-step từng mẫu không được lưu**; baseline tính lại dùng
   toàn bộ cặp t → t+1, biện minh bằng việc số mẫu valid đã lưu bằng
   đúng số cặp ứng viên (CartPole 6.114/6.114, LunarLander 7.381/7.381).
7. **Đa seed (Track A, 23/11/2026):** BART chạy lại seeds 1–3 cho
   CartPole 91,69% ± 0,15pp acc / 91,62% ± 0,11pp F1 và LunarLander
   83,58% ± 1,36pp acc / 82,86% ± 1,30pp wF1 (n=4, gồm seed 99 gốc).
   Số seed 99 giữ làm số chính; mean ± std làm khoảng tin cậy.
   Macro-F1 LunarLander dao động mạnh (69,58% ± 5,28pp) — không dùng
   macro-F1 đơn seed làm số chính. Timing PC/FCI/GES 5 lần là wall-clock
   dưới tải chung, không so với Table 1.

---

## 2. Điều kiện chạy — tác giả vs nhóm (Mục 3)

| Điều kiện | Tác giả (paper + repo) | Nhóm (Mục 3) |
|---|---|---|
| Agent | Paper viết "trained RL agents"; repo không có code train, notebook dùng heuristic | Heuristic của repo tác giả, không train RL (đúng repo) |
| CartPole | 200 episode (paper §5.1) | 200 episode / 6.115 transition, seed 99, CartPole-v0 |
| LunarLander | 200 episode (paper); notebook fidelity dùng 30 episode, notebook timing dùng 20 | **200 episode / 50.141 transition, seed 99, LunarLander-v2 (Track B, 23/11/2026)**; 30-ep gốc 7.382 transition giữ làm lịch sử |
| PongDuel | 200 episode (paper); #Rep ghi 12 nhưng notebook dùng 20 cột quan sát + 1 action = 21 cột | 200 episode / 74.445 transition, seed 99, PongDuel-v0 |
| MicroRTS | 500 episode (tác giả xác nhận qua email 30/11/2026: chạy agent đã train 500 episode và ghi các strategy state duy nhất; paper §5.1 ghi 200; tên file `scm500_hte` trong repo cũng gợi ý 500) | **500 episode / 25.158 transition (Track C vòng 3, 01/12/2026)** — đúng protocol 500-ep của tác giả; 200-ep 10.001 transition (đúng paper §5.1) giữ làm đối chiếu; 100-ep gốc 4.924 transition giữ làm lịch sử |
| BART | R `dbarts` qua rpy2, 4 chain, `nskip=200, ndpost=125, nchain=4, nthread=4, seed=99` | R `dbarts` qua rpy2, 4 chain, 1 thread, từng target chạy process riêng (tránh chết im) |
| Split fidelity | Notebook: test 40%, seed 10 (CartPole không phân tầng, LunarLander phân tầng) | Baseline tính lại theo đúng notebook; BART CartPole dùng split phân tầng (xem caveat §1.4.3) |

---

## 3. Thời gian học cấu trúc (Efficiency) — KHÔNG SO TRỰC TIẾP ĐƯỢC

### 3.1. Số của tác giả (Table 1, giây)

| Môi trường | PC (s) | FCI (s) | CausalXRL (s) |
|---|---:|---:|---:|
| CartPole | 1,7 | 0,8 | 0,1 |
| LunarLander | 12,6 | 5,1 | 0,3 |
| PongDuel | 23,2 | 8,7 | 0,5 |
| MicroRTS-Lite | 20,9 | 7,4 | 0,5 |

### 3.2. Số của nhóm (Mục 3, giây, wall-clock thật)

| Môi trường | PC (s) | FCI (s) | BART (s) |
|---|---:|---:|---:|
| CartPole | 0,076 | 0,061 | 242,19 (tổng 5 process target riêng lẻ) |
| LunarLander | 0,197 (8 cột state) | 0,799 (8 cột state) | 1.086,40 (tổng 12 process target riêng lẻ) |
| PongDuel | 0,997 (basis 10 cột độc lập) | 0,957 (basis 10 cột độc lập) | 35.531,20 ≈ 9,9 giờ (tổng 21 process target riêng lẻ) |
| MicroRTS-Lite | Không chạy ở Mục 3 | Không chạy ở Mục 3 | 498,3 (13 lượt fit: 12 target state + target action; `light2` hằng bỏ qua; 100 episode — nhóm 2, không phải protocol Table 1) |

Nguồn từng cột (đọc kỹ trước khi trích): PC/FCI ở 3 môi trường gym là
số **trích sẵn** từ `metrics.json` của Mục 3. Thời gian dưới 1 giây phụ
thuộc máy/phiên chạy; chỉ nên đọc bậc độ lớn. PC/FCI của MicroRTS chưa
từng chạy ở Mục 3.

**Bổ sung 23/11/2026 (Track A):** timing PC/FCI/GES chạy lại 5 lần
(wall-clock, causal-learn thuần): CartPole PC 0,086 ± 0,029 s / FCI
0,143 ± 0,038 s / GES 0,189 ± 0,004 s (7 cạnh); LunarLander PC 0,783 ±
0,273 s / FCI 2,153 ± 1,008 s / GES 1,817 ± 0,723 s (18 cạnh) — đo dưới
tải chung với các track song song, **không dùng để "khớp" Table 1**.
BART structure: CartPole 445,45 ± 147,47 s (5 lần), LunarLander
1.552,61 ± 325,65 s (4 lần). MicroRTS 500-ep: BART 2.726,4 s (Track C
vòng 3); 200-ep: 1.026,8 s (100-ep: 498,3 s). Xem
`muc3/track-a-multiseed/summary/track_a_summary.json` và
`muc3/track-c-microrts/results/TRACK-C-REPORT-500EP.md`.

### 3.3. Vì sao không so được

Thời gian của tác giả trong Table 1 **không phải wall-clock BART thật**:
notebook `eval_time_*` trong repo đo bằng một khối mô phỏng (dữ liệu
ngẫu nhiên `np.random.rand` + cộng dồn thời gian tính quantile của
`CITestFast`). Thời gian của nhóm là wall-clock thật của BART. Hai cách
đo cho kết quả ngược hướng nhau (tác giả: CausalXRL nhanh hơn PC/FCI
hàng chục lần; nhóm: BART chậm hơn PC/FCI hàng trăm–hàng chục nghìn
lần) — đó là khác biệt về **cách đo**, không phải bằng chứng ai đúng
ai sai.

Riêng PC/FCI của nhóm ở PongDuel phải chạy trên basis 10 cột độc lập
(vì 20 cột gốc có cột trùng/one-hot phụ thuộc, ma trận tương quan suy
biến làm Fisher-Z lỗi) — đã ghi rõ, không so thẳng với paper.

---

## 4. Đồ thị nhân quả toàn cục

### 4.1. Mục 3 — đồ thị học bằng BART thật (phương pháp hte)

| Môi trường | Số target | Tổng số cạnh (tổng số nguyên nhân) | Nguồn |
|---|---:|---:|---|
| CartPole | 5 | 13 | `muc3/results/cartpole/metrics.json` (cha của `push`: x, θ, push) |
| LunarLander | 12 | 44 (30-ep gốc); **56 (200-ep, Track B)** | `muc3/results/lunarlander/metrics.json`; 200-ep: `muc3/track-b-lunarlander-200ep/results/lunarlander/metrics.json` (caveat: cause sets dao động giữa các lần chạy — không đọc từng cạnh thêm/bớt như kết luận chắc chắn) |
| PongDuel | 21 | 53 | `muc3/results/pongduel/targets/target_0..20.json` (2 target không có nguyên nhân nào) |
| MicroRTS | 13 state (12 tính được + `light2` hằng) + target action | **22 (500-ep, Track C vòng 3)**; 24 (200-ep, Track C); 23 (100-ep gốc) | `muc3/track-c-microrts/results/graph_500ep/microrts_graph.json` — 500 episode / 25.158 transition (200-ep: `graph_200ep/microrts_graph.json`, 10.001 transition); đồ thị 20 cạnh/10 episode cũ giữ làm lịch sử (thực ra 8 episode duy nhất + 109 hàng trùng) |

Tác giả không báo tổng số cạnh cho 3 môi trường gym trong paper nên
bảng này không có cột tác giả để đối chiếu. **Cập nhật nhóm 1:** ảnh
đồ thị Mục 3 (CartPole 13, LunarLander 44, PongDuel 53 cạnh) đã vẽ và
lưu trên Drive (thư mục `muc3/results/` trong "XRL - file nhi phan"),
kèm case study local kiểu Hình 4 của paper (hàng replay 1131, góc cột
+0,2075 rad). Chưa phân tích trọng số cạnh.

**Cập nhật 23/11/2026 (Tracks A/C/F/G):** CartPole đa seed 12–13 cạnh
(mean 12,75 ± 0,50); LunarLander đa seed 39–48 cạnh (mean 44,00 ±
3,74). MicroRTS 500-ep 22 cạnh, Jaccard 0,353 so với đồ thị 200-ep
(200-ep 24 cạnh, Jaccard 0,343 so với đồ thị 100-ep) — không trích số
cạnh mà không kèm cảnh báo độ nhạy dữ liệu; 22 cạnh không phải "ổn định
hơn" 24 cạnh.
PongDuel seed 2: 52 cạnh (stored 53), Jaccard 0,810, 14/21 target giống
hệt. Trọng số cạnh (Track G, diagnostic): CartPole 10/13 cạnh đã lưu
ổn định, 2 cạnh refit-only fragile; ATE LunarLander xem §5.

## 5. Độ nhạy theo ngưỡng CI (sensitivity) — chỉ so xu hướng

Tác giả (Appendix D + Hình 8, **MicroRTS**): 90% → 95% mất 5 cạnh
(Base xanh→Worker xanh, Worker đỏ→Base xanh, Barrack đỏ→Heavy đỏ,
Worker đỏ→Barrack đỏ, Ranged đỏ→Base xanh); 95% → 99% mất thêm 3 cạnh
(Barrack đỏ→Worker xanh, Heavy xanh→Ranged xanh, Ranged xanh→Heavy
xanh). Số cạnh đếm từ Hình 8: 21 → 16 → 13 (khớp với số cạnh mất trong
text; paper không ghi tổng số cạnh bằng chữ).

Nhóm: **chưa có số sensitivity trong repo hiện tại.** Số sensitivity
CartPole/LunarLander chạy trước đây đã gỡ khỏi repo ngày 16/11/2026
(còn trong lịch sử git); khi nào chạy lại thì ghi
kèm mức CI và chỉ so xu hướng với số của tác giả, không so số tuyệt đối
(vì khác môi trường).

**Cập nhật 23/11/2026 (Track G — diagnostic, không phải Algorithm 1
của paper):** ATE LunarLander tính từ ITE draws (repo `bart.ATE` thật,
CI loại 0): từ draws 51/47/36 cạnh (90/95/99%); fit mới repo-faithful
46/40/34; kiểm chứng chéo 144/144 (Δ ~1e-14). ATE vs HTE Jaccard
~0,54–0,59 — hai cách hỏi khác nhau, không dùng tập ATE thay đồ thị
95% đã lưu. CartPole refit HTE 15/12/10 cạnh (90/95/99%); 2 cạnh
fragile (`pole_velocity→push` 0,6907; `pole_velocity→pole_angle`
0,0259), **cả hai đều không phải cạnh đã lưu**; 10/13 cạnh đã lưu ổn
định; cạnh ổn định yếu nhất `cart_velocity→cart_position` 0,0186.
Trọng số là mean |ITE| trên input chuẩn hóa — không phải hệ số nhân quả
có đơn vị vật lý. Xem `muc3/track-g-ate-edgeweights/REPORT.md`.

---

## 6. MicroRTS + dashboard

| Hạng mục | Tác giả | Nhóm |
|---|---|---|
| Fidelity MicroRTS-Lite (Table 1) | LM 75,3%/74,5%; DT 80,3%/82,2%; CausalXRL 86,0%/85,9% | **Không đo được, đã chẩn đoán tới cấp cơ chế (nhóm 3)** — tập valid rỗng: cờ local ⊆ nguyên nhân toàn cục, BART cho `action` chỉ có 1 nguyên nhân (`heavy2`) nên ngưỡng >1 cờ không thể đạt được; 13/14 cột treatment có 0 cluster HTE có ý nghĩa. Không nới ngưỡng, không sinh số mới. Bản không-lọc lệch protocol giữ làm lịch sử audit. **Cập nhật 23/11/2026 (Track C, 200 ep): valid set vẫn rỗng** (0/5.832 construction A, 0/6.562 construction B; cause duy nhất của action nay là chính `action`); fallback GROUP-DEFINED (nofilter, construction A) BART **26,75% / 29,38%** (100-ep: 25,15% / 27,62%), thua majority 63,27% — **không so với Table 1**; construction B không fit được BART trên 200-ep. **Cập nhật 01/12/2026 (Track C vòng 3, 500 ep đúng protocol của tác giả): valid set vẫn rỗng** (0/14.866 construction A, 0/16.665 construction B; cause duy nhất của action nay là `timestep`); fallback GROUP-DEFINED (nofilter, construction A) BART **24,94% / 27,51%**, thua majority 64,02% — **không so với Table 1**. Tăng dữ liệu lên đúng 500 episode không giải quyết được: vấn đề là cấu trúc, không phải cỡ mẫu |
| Thời gian học cấu trúc | PC 20,9 s / FCI 7,4 s / CausalXRL 0,5 s (timer mô phỏng) | BART 498,3 s (13 lượt fit: 12 target state + target action, 100 ep — nhóm 2); 200-ep: 1.026,8 s (Track C); **500-ep: 2.726,4 s (Track C vòng 3)**; PC/FCI MicroRTS không chạy ở Mục 3. Wall-clock thật, **KHÔNG SO ĐƯỢC** với timer mô phỏng |
| Env MicroRTS thật + agent PPO | Có (checkpoint riêng, không công bố trong repo) | **Chạy được**: checkpoint `agent-3.pt` từ nguồn công khai (S3 của repo gym-microrts-paper, 21.734.570 byte, SHA-256 `ad21e903…`, 5.433.185 tham số, `load_state_dict(strict=True)` OK) — **đã xác minh trùng byte với bản tác giả gửi qua email 30/11/2026** (SHA-256 `ad21e903…60db`, kiểm chứng 01/12/2026), nên caveat nguồn gốc đóng hẳn; JVM + PPO trả 2 action hợp lệ thật; `run_num_steps(3)` chạy được trên map có sẵn và map `case1.xml` |
| Sửa import `stratvis` | (lỗi trong repo tác giả) | Sửa 22 chỗ trong 8 file `.py` (`stratvis.` → `cxrl_microRTS.`), patch `muc3/stratvis-fix.patch` áp sạch lên cây gốc |
| Dashboard Flask | Có (dùng trong expert study) | **Chạy được: 9 lượt kiểm tra trên 7 route đều 200** (nhóm 2–3): `/`, `/utt_to_uht`, `/read_xml_map`, `/get_board_state`, `/compute_global_causal`, `/get_local_causal` (3 step), `/run_env_episode`. `/get_board_state` và `/compute_global_causal` sửa ở nhóm 2; `/get_local_causal` sửa ở nhóm 3 (patch `muc3/dashboard-local-causal-fix.patch`, danh sách cột suy từ dữ liệu thay vì hard-code 10 cột). Cần `R_LIBS` trỏ tới dbarts và gọi `/compute_global_causal` trước. Các route còn lại của tác giả không thử từng cái |
| Đồ thị toàn cục MicroRTS | Có (Hình 3, Hình 8; 500 episode theo xác nhận email 30/11/2026) | **500 episode / 25.158 transition** thật (Track C vòng 3), 12/13 target state tính được (target `light2` hằng, bỏ qua đúng luật `infer_DBN`) + target action (1 nguyên nhân `timestep`), **22 cạnh** (200-ep: 24 cạnh, nguyên nhân của action là chính `action`; 100-ep gốc: 23 cạnh, nguyên nhân của action là `heavy2`). Jaccard 500-ep vs 200-ep 0,353; Jaccard 200-ep vs 100-ep 0,343; refit lần 2 trên cùng dữ liệu 200-ep giống hệt lần 1 (Jaccard 1,000). Nhiều cạnh tự vòng; chỉ chứng minh pipeline chạy đầu-cuối, không phải bản sao kết quả tác giả |
| File dữ liệu `data/` | Không có trong repo công khai (README bảo liên hệ tác giả) | Thư mục `data/` **tự sinh từ dữ liệu 100 episode** (nhóm 2) để dashboard chạy; dữ liệu gốc của tác giả vẫn thiếu |

Chi tiết: `muc3/microRTS-thu-nghiem.md` + log. Checkpoint `.pt`
**không** đưa vào repo (không rõ quyền tái phân phối); lấy lại bằng
script Range-fetch + SHA-256 ghi trong báo cáo.

---

## 7. Counterfactual (phản thực, DiCE)

| Hạng mục | Tác giả | Nhóm |
|---|---|---|
| Phương pháp | `XRL.counterfactual()` dùng DiCE, 40 counterfactual thô, rồi lọc simplify + dominating | Chạy được **sau khi sửa code tác giả trên bản copy** (patch `muc3/xrl-counterfactual-fix.patch` + patch đa lớp `muc3/xrl-multiclass-fix.patch`): code gốc sập 100% khi gọi (`self.exp` và `self.state_features` không tồn tại, `self.pi` là hàm thuần không có `.predict`) |
| Chạy thử | Không có số counterfactual nào báo trong paper (chỉ mô tả phương pháp + UI) | Bước 3: 1 query CartPole (hàng replay số 6, action 0 → muốn 1, seed 99, 200 episode, 6.115 transition): DiCE sinh **40** → còn **2** counterfactual; cả **2/2 kiểm chứng độc lập bằng hàm policy gốc đều lật 0→1**. **Nhóm 2 (mở rộng): 6 query CartPole → 9/9 lật + 4 query LunarLander (4 action, sửa đa lớp) → 16/16 lật; tổng 25/25** kiểm chứng bằng policy gốc |
| Phạm vi khác | — | **Không làm**: counterfactual cho PongDuel, MicroRTS; DiCE ở đây là phương pháp `random`, không phải `genetic`/`kdtree` |

Chi tiết: `muc3/counterfactual-thu-nghiem.md`.

---

## 8. Expert study (nghiên cứu chuyên gia)

| Hạng mục | Tác giả | Nhóm |
|---|---|---|
| Chuyên gia | 8 người (E1–E8), >7 năm kinh nghiệm RTS, trung bình >1.000 giờ chơi; IRB 1020950; $8/giờ; Zoom, think-aloud, crossover | **Không làm** — không có chuyên gia, không có IRB, không có nghiên cứu người dùng |
| Dự đoán hành vi | CausalXRL 8/8 đúng vs SHAP 4/8 đúng | **Không làm** |
| Điểm Likert 1–5 | Hầu hết chỉ số giải thích >4 ("somewhat agree"); mọi chỉ số tin cậy của mô hình local >4 | **Không làm** |
| Tính chất | Tác giả tự ghi là bằng chứng khám phá (exploratory/suggestive), số người tham gia hạn chế, không đủ power thống kê | — |

---

## 9. Những gì còn thiếu / chưa làm được (tóm tắt)

1. Fidelity MicroRTS theo Table 1: **không đo được, đã chẩn đoán tới
   cấp cơ chế** (nhóm 3) — không phải "không làm". **Cập nhật 23/11/2026
   (Track C): gấp đôi dữ liệu lên 200 episode cũng không giải quyết
   được — tập valid vẫn rỗng**; fallback GROUP-DEFINED 26,75%/29,38%.
   **Cập nhật 01/12/2026 (Track C vòng 3): mở rộng lên đúng 500 episode
   theo protocol của tác giả cũng không giải quyết được — tập valid vẫn
   rỗng (0/14.866 construction A, 0/16.665 construction B)**; fallback
   GROUP-DEFINED 24,94%/27,51%. Kết luận: vấn đề là cấu trúc, không
   phải cỡ mẫu. Thời gian học cấu trúc MicroRTS: đã có BART (nhóm 2),
   xem §3.2/§6. Dashboard đã sửa xong (9 lượt kiểm tra trên 7 route đều
   200).
2. Expert study: **không làm**.
3. ~~Weighted-F1 của BART LunarLander: không tính được~~ — **đã khôi
   phục: 81,52%** (nhóm 1). **Cập nhật 23/11/2026 (Track B): 200
   episode cho 82,69%** (gap còn −3,91pp).
4. Fidelity BART phân loại cho PongDuel: ~~chỉ có PROXY hồi quy~~ —
   **cập nhật 23/11/2026 (Track D): số GROUP-DEFINED 92,51% / 92,47% /
   84,10%** (one-vs-rest BART, n_test=29.778); fidelity theo protocol
   paper không đo được (tập valid rỗng về mặt cấu trúc); repo không có
   BART phân loại theo đúng notebook của tác giả.
5. GES (baseline học cấu trúc thứ ba paper nhắc tới): đã chạy ở nhóm 3
   nhưng **đã gỡ khỏi repo ngày 16/11/2026** (còn
   trong lịch sử git); hiện repo không còn số GES.
6. ~~Ảnh đồ thị Mục 3, case study local kiểu Hình 4: không làm~~ —
   **đã làm ở nhóm 1** (ảnh trên Drive + case study hàng 1131). Phân
   tích trọng số cạnh: **cập nhật 23/11/2026 (Track G): đã có** —
   CartPole refit (10/13 cạnh đã lưu ổn định, 2 cạnh fragile) +
   ATE LunarLander (xem §5); trọng số là diagnostic, không thay đồ thị
   đã lưu.
7. Sensitivity theo ngưỡng CI: chưa có trong repo hiện tại (số
   CartPole/LunarLander cũ đã gỡ ngày 16/11/2026,
   còn trong lịch sử git).
8. Counterfactual cho PongDuel/MicroRTS: **không làm** (CartPole +
   LunarLander heuristic 25/25, nhóm 2).
9. Train agent RL / so sánh XRL trained-vs-heuristic: không thuộc phạm
   vi tái lập của repo này, không làm.
10. Mask valid-step từng mẫu của Mục 3 không được lưu. Số baseline DT
    LunarLander cũ trong `metrics.json` (accuracy 78,80%, macro-F1
    62,75%) không tái hiện được đúng bằng script đã commit: accuracy
    khớp `random_state=99`, còn macro-F1 không khớp cả `random_state=1`
    lẫn 99 — số tính lại theo đúng protocol notebook
    (`random_state=1`) là 79,14% / 63,25% (xem
    `muc3/results/baselines_recomputed.md`).
11. Số cạnh Hình 8 của tác giả (21/16/13) là số đếm từ hình, paper chỉ
    ghi số cạnh mất (5 rồi 3) bằng chữ — khi trích thì ghi rõ là đếm
    từ hình.
12. Biểu đồ so sánh cũ (kèm cột GES và số sensitivity): đã gỡ khỏi repo
    ngày 16/11/2026; ảnh cũ còn trên Drive, không
    trích số từ đó.

---

## 10. Merge Tracks A–G — 23/11/2026 (tóm tắt số chốt; Track C vòng 3 merge 01/12/2026)

| Track | Số chốt | File nguồn |
|---|---|---|
| A — Đa seed BART | CartPole 91,69% ± 0,15pp / 91,62% ± 0,11pp; LunarLander 83,58% ± 1,36pp / 82,86% ± 1,30pp wF1 (n=4) | `muc3/track-a-multiseed/summary/track_a_summary.json` |
| A — Split fix CartPole | BART 92,86% / 92,70% (split notebook, chung test rows với LR 90,64% / DT 95,45%) | `muc3/track-a-multiseed/seed99/cartpole/` |
| A — Timing 5 lần | PC/FCI/GES wall-clock (xem §3.2); BART CartPole 445,45 ± 147,47 s (5 lần), LunarLander 1.552,61 ± 325,65 s (4 lần) | `muc3/track-a-multiseed/seed99/timing/timing_5run.json` |
| B — LunarLander 200 ep | 83,11% / 82,69% / 72,80% macro; 56 cạnh; gap wF1 −3,91pp | `muc3/track-b-lunarlander-200ep/TRACK-B-REPORT.md` |
| C — MicroRTS 500 ep (vòng 3, 01/12/2026) | **25.158 transitions; 22 cạnh; dedup 0 dòng; valid set vẫn rỗng (0/14.866 A, 0/16.665 B); fallback GROUP-DEFINED 24,94% / 27,51%** (200-ep: 10.001 transitions; 24 cạnh; 26,75% / 29,38%) | `muc3/track-c-microrts/results/TRACK-C-REPORT-500EP.md` (200-ep: `TRACK-C-REPORT-200EP.md`) |
| D — PongDuel | Valid rỗng (59.050 / 15.394 / 0); GROUP-DEFINED 92,51% / 92,47% / 84,10% (seed 42: 92,22% / 92,18% / 83,94%); #Rep=12 đã giải thích; notebook-literal 47,45% (chú thích) | `muc3/track-d2-pongduel-measure/MERGE-NOTE.md` |
| D — PongDuel seed 2 | 53 vs 52 cạnh, Jaccard 0,810, 14/21 target giống hệt | `muc3/track-f-remaining-gaps/results/pongduel-seed2/comparison_vs_stored.md` |
| F — Gap còn lại | G6-LL không có gap; G5 diagnostic; G10/G13/G15 đã đóng | `muc3/track-f-remaining-gaps/GAPS-CLOSURE-REPORT.md` |
| G — ATE / trọng số cạnh | ATE LL fresh 46/40/34, Jaccard vs HTE ~0,54–0,59; CartPole 10/13 cạnh đã lưu ổn định, 2 fragile refit-only | `muc3/track-g-ate-edgeweights/REPORT.md` |

Nhãn bắt buộc khi trích: số PongDuel và fallback MicroRTS là
**GROUP-DEFINED** (không so Table 1); số Track G là **diagnostic**
(không đổi headline).
