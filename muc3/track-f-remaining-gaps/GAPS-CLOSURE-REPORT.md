# Báo cáo đóng các gap còn lại — Mục 3 CausalXRL (Track F)

Ngày: 2026-11-22. CPU-only, $0, không Modal, không API trả phí.
Không ghi đè file Mục 3 gốc. Mọi output mới dưới `~/workspace/xrl-muc3-fixes/track-f-remaining-gaps/`.
Không ghi gì vào report/deck/trang project/repo/Drive — báo cáo trước, Triệu quyết merge.

## 0. Phạm vi

Track F xử lý các gap còn mở trong `../AUDIT.md` sau khi Track A–E và Track D
vòng 2 xong, theo lệnh Triệu 2026-11-22 ~11:59 ("hoàn thiện hết track D đi,
track C nữa, còn làm được gì thì cứ làm"). Track C vòng 2 (thu 100 episode
MicroRTS mới) và Track D hoàn thiện chạy song song bởi agent khác — Track F
KHÔNG động vào chúng, chỉ chạy một BART tại một thời điểm và giữ mỗi process
dưới ~2 GB để không cạnh tranh với tiến trình thu thập MicroRTS.

## 1. G6 — LunarLander split check: KHÔNG CÓ GAP ✅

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
stratified — Track A đã sửa: 92,86%/92,70%) KHÔNG tồn tại ở LunarLander vì
notebook LunarLander có stratify. Không cần chạy lại. Chi tiết:
`results/g6_lunarlander_split_check.md`.

## 2. G5 — LunarLander timestep diagnostic: CHỈ LÀ DIAGNOSTIC ✅

Timestep (số bước đã trôi trong episode, 0-based) được thêm làm cột input thứ
13, target vẫn là 12 cột t+1 gốc. Không cần thu lại dữ liệu: biên episode được
khôi phục chính xác từ replay đã lưu — trong một episode
`states[i+1] == next_states[i]` từng bit; 29 biên → 30 episode; độ dài mỗi
episode theo số transition đã lưu khớp đúng metadata − 1 (transition cuối bị
loại khi thu thập nhưng vẫn tính vào `steps`): mean 246,07, min 168, max 753.
Kiểm chứng: `results/lunarlander-timestep/timestep_reconstruction_check.json`
(exact_match_mean/min/max đều true). Script:
`scripts/build_timestep.py`. Chạy bằng `scripts/bart_target.py` của Track A
(cùng `infer_causes_hte`, dbarts 0.9.34, replay seed-99 30 ep, sha256
`11ef1ea6…`).

| Target | Stored (không timestep) | Diagnostic (có timestep) | Timestep là cause? |
|---|---|---|---|
| 0 x | [x, vx] | [x, vx] | Không |
| 1 y | [y] | [y] | Không |
| 2 vx | [vx, angle] | [vx, angle] | Không |
| 3 vy | [vy, left_contact] | [vy, left_contact] | Không |
| 4 angle | [angle, angular_velocity, left_contact, right_contact, fire_right_engine] | [angle, angular_velocity] | Không |
| 5 angular_velocity | [angular_velocity] | [angular_velocity] | Không |
| 6 left_contact | [y, vy, left_contact, right_contact] | [y, left_contact, right_contact] | Không |
| 7 right_contact | [x, y, vy, left_contact, right_contact] | [y, left_contact, right_contact] | Không |
| 8 do_nothing | [vy, left_contact, right_contact, do_nothing, fire_main_engine] | [vy, angle, left_contact, do_nothing, fire_main_engine] | Không |
| 9 fire_left_engine | [vx, vy, angle, angular_velocity, left_contact, fire_left_engine, fire_main_engine] | [vx, vy, angular_velocity, fire_left_engine, fire_main_engine] | Không |
| 10 fire_main_engine | [x, vy, left_contact, right_contact, fire_main_engine] | [x, y, vy, left_contact, right_contact, fire_main_engine, timestep] | **Có** |
| 11 fire_right_engine | [vx, vy, angle, angular_velocity, fire_right_engine] | [vx, vy, angle, angular_velocity, fire_right_engine] | Không |

Tổng cạnh: stored 44 → diagnostic 38. Timestep chỉ là cause của **1/12**
target (fire_main_engine). 5 target khác (4, 6, 7, 8, 9) đổi tập cause mà
không liên quan gì tới timestep — đó là nhiễu refit (cùng dữ liệu, chạy lại
đã đổi cause set; đã chứng minh ở Track A CartPole và Track D vòng 2).
Với 1/12 và nhiễu refit đã đo được, bằng chứng timestep thuộc về đồ thị là
quá yếu. **Kết luận: chỉ là diagnostic — KHÔNG đổi đồ thị chính, KHÔNG đổi
bất kỳ số headline nào theo kết quả này.** Chi tiết từng target:
`results/lunarlander-timestep/timestep_comparison.json`. (So sánh: CartPole
diagnostic của Track A — timestep không là cause của target nào trong 5 target.)

## 3. G2 — PongDuel second seed (độ ổn định cấu trúc)

**Pilot (target 20, action) — XONG, refit giống hệt stored.** Chạy lại
`infer_causes_hte` cho target 20 (encoded_action) trên cùng replay 74.444
dòng (cùng dữ liệu, realisation mới — hàm dùng split không seed nên mỗi lần
chạy là một lần rút mới). Kết quả: causes **[agent1_row]** — giống hệt stored
([agent1_row], stored elapsed 1.898,5 s). Pilot elapsed **1.937,4 s**
(32,3 phút). Khác với refit HTE-95% của Track D vòng 2 (cho tập cause rỗng):
đó là thủ tục khác (split seed cố định + kiểm chứng theo cụm), không phải
lệnh `infer_causes_hte` gốc — hai kết quả không mâu thuẫn, chúng đo hai thứ
khác nhau.

**Ngoại suy chi phí full run (21 target):** tổng stored của 21 target là
35.531 s (9,87 giờ); pilot/stored cho target 20 là 1,020. Ngoại suy A (tốc
độ pilot × 21): 40.685 s = **11,30 giờ**. Ngoại suy B (tổng stored × 1,020):
36.259 s = **10,07 giờ**. Cả hai đều ≤ ngưỡng ~12 giờ trong brief → **full
run đã khởi động** (driver `scripts/run_pongduel_seed2_full.sh`, resume-safe:
bỏ qua target đã có file JSON; target 20 đã xong nhờ pilot nên chỉ còn 20
target). Bắt đầu 2026-11-22 ~07:08 UTC, dự kiến xong sau ~10 giờ (có thể lâu
hơn nếu Track C/D vẫn chiếm CPU; VM restart ~2 giờ/lần sẽ giết driver nhưng
chạy lại script là tiếp tục từ target chưa xong). **So sánh đầy đủ 53 cạnh
(stored) vs đồ thị seed 2 sẽ được bổ sung khi full run xong — hiện chưa có.**

**Sự cố pilot:** lần chạy pilot đầu bị VM restart giết ở ~25 phút (chưa có
output vì script chỉ ghi file cuối cùng); R hệ thống mất sau restart và
`apt-get update` bị kẹt 11 phút ở 0% CPU — đã kill process kẹt, chạy lại
update (~6 phút), cài lại R 4.3.3, kiểm chứng dbarts OK rồi chạy lại pilot.
Chi tiết: `PROVENANCE.md`.

## 4. Re-check G10 / G13 / G15: đã đóng, xác nhận lại ✅

- **G10 (timing 5 lần):** `track-a-multiseed/seed99/timing/timing_5run.json` tồn
  tại, reps=5, ghi rõ là wall-clock và "NOT the authors' simulated-cost timer
  ... Table 1 efficiency numbers are therefore not comparable". Không còn gì
  để làm — Table 1 Efficiency không fix được (đã ghi trong audit).
- **G13 (valid-mask):** `muc3/scripts/cartpole_bart_fidelity.py` dòng 27–39 có
  lọc per-row (valid = các dòng có >1 local cause ngoài action; valid
  6.114/6.114) — đúng protocol notebook. Không phải gap.
- **G15 (baselines):** `muc3/results/lunarlander/metrics.json` và
  `muc3/results/cartpole/metrics.json` đã có LR/DT tính lại theo đúng notebook
  protocol (LunarLander LR 77,21% / DT 78,80% accuracy;
  CartPole LR 90,76% / DT 98,20% accuracy — đọc từ `metrics.json` hiện tại;
  số aligned-split trong Track A). Không cần fix.

## 5. Không đuổi theo (theo brief)

- MicroRTS 500 episode: paper text nói 200; 500 chỉ là suy đoán từ tên file
  `scm500_hte.pickle`. Track C vòng 2 đang thu đủ 200.
- Expert study (§6, 8 chuyên gia): sinh viên không làm được.

## 6. Trạng thái gap toàn audit (sau Track F)

| Gap | Trạng thái sau Track F |
|---|---|
| G1 episode (LL 30→200, MicroRTS 100→200) | LL xong (Track B); MicroRTS đang chạy (Track C vòng 2) |
| G2 seed/run | CartPole + LL xong (Track A); PongDuel: pilot xong (action refit giống hệt stored), full run 21 target ĐANG CHẠY (ETA ~10 giờ, resume-safe) — so sánh 53 cạnh sẽ bổ sung khi xong |
| G3 policy (trained agent) | Không làm — ngoài phạm vi tái lập |
| G4 dedup | Đóng bằng kiểm chứng: 0 hàng loại (Track C vòng 1) |
| G5 timestep | CartPole + LunarLander đều chỉ là diagnostic, không đổi số chính |
| G6 split | CartPole sửa xong (Track A); LunarLander không có gap (Track F §1) |
| G7 lệch LL −5,08pp | Thu còn −3,91pp (Track B); còn lệch, không cam kết khớp paper |
| G8 PongDuel proxy | NO-GO protocol (Track D vòng 1); metric group-defined 92,51% (vòng 2) |
| G9 MicroRTS fidelity | Vẫn mở — chờ dữ liệu 200 ep (Track C vòng 2) |
| G10 Table 1 Efficiency | KHÔNG FIX ĐƯỢC (timer simulated của tác giả) |
| G11 BART hyperparams | Không phải gap (paper im lặng, repo có default) |
| G12 expert study | KHÔNG LÀM ĐƯỢC |
| G13 valid-mask | Không phải gap (đã kiểm tra) |
| G14 phiên bản env | Không kiểm chứng được với paper (ghi chú) |
| G15 baselines | Xong từ 2026-11-12, xác nhận lại ở Track F |

## 7. File giao

- `results/g6_lunarlander_split_check.md`
- `results/lunarlander-timestep/` — `timestep.npy`, `timestep_reconstruction_check.json`,
  `timestep_comparison.json`, `targets/target_{0..11}.json`
- `results/pongduel-seed2/` — pilot target 20 xong (`targets/target_20.json`,
  1.937,4 s, causes [agent1_row]); full run đang chạy, các target còn lại sẽ
  được thêm vào và bổ sung manifest khi xong
- `scripts/` — `build_timestep.py`, `pongduel_bart_target.py`,
  `run_timestep_pilot_rest.sh`, `run_timestep_remaining.sh`,
  `run_pongduel_pilot.sh`, `run_pongduel_seed2_full.sh`
- `logs/` — log từng target
- `MANIFEST.sha256` — kiểm chứng các file đã có tại thời điểm báo cáo (file
  của full run PongDuel sẽ được thêm khi run xong)

## 8. Cập nhật 01/12/2026 (Track C vòng 2–3 — thay thế các dòng "đang chạy" ở §5–§6)

- **G1 (MicroRTS episode): đã đóng ở 500 episode.** Track C vòng 2 thu
  đủ 200 episode (23/11/2026, 10.001 transition); vòng 3 mở rộng lên
  500 episode (01/12/2026, 25.158 transition). Dòng §5 "500 chỉ là suy
  đoán từ tên file `scm500_hte.pickle`" đã bị thay thế: tác giả xác nhận
  qua email 30/11/2026 protocol của các model đã train của họ là chạy
  agent 500 episode và ghi các strategy state duy nhất; checkpoint
  `agent-3.pt` nhóm dùng đã xác minh trùng byte với bản tác giả gửi
  (SHA-256 `ad21e903…60db`, kiểm chứng 01/12/2026).
- **G9 (MicroRTS fidelity): vẫn mở về mặt cấu trúc, không còn là "chờ
  dữ liệu".** Ở 500 episode, tập valid theo protocol notebook vẫn rỗng
  (0/14.866 construction A, 0/16.665 construction B; action chỉ có 1
  nguyên nhân toàn cục `timestep`); fallback GROUP-DEFINED (nofilter,
  construction A) BART 24,94% / 27,51%, thua majority 64,02% (200-ep:
  26,75% / 29,38%, majority 63,27%). Đồ thị 500-ep: 22 cạnh (200-ep: 24
  cạnh), Jaccard 0,353; dedup loại 0 dòng. Chi tiết:
  `muc3/track-c-microrts/results/TRACK-C-REPORT-500EP.md` (200-ep:
  `TRACK-C-REPORT-200EP.md`).
