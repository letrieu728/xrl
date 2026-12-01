# CartPole — chạy lại fidelity trên split không phân tầng của notebook (G6)

Mục 3 CausalXRL, gap G6 (audit 15 gap). Ngày chạy: 21–22/11/2026 (giờ
log UTC; +07:00 = UTC+7). CPU-only, $0, không Modal, không API trả phí.
**Không ghi đè file Mục 3 gốc** — output nằm trong thư mục này
(`muc3/cartpole/`).

## Môi trường chạy (đã xác minh)

- BART venv: `~/workspace/step3-scratch/venv` (Python 3.12.3, numpy 1.26.4, scikit-learn 1.5.2),
  `R_HOME=/usr/lib/R`, `R_LIBS=~/workspace/R-lib`, R 4.3.3, **dbarts 0.9.34** (qua rpy2 3.5.17).
- Repo tác giả: `~/workspace/step3-scratch/causal-xrl-copy` (yanmluk/causal-xrl @ ae9096e).
- Script gốc Mục 3 được **copy và tham số hoá**, không sửa bản gốc.
- VM ~1,5 CPU chia sẻ, có tiến trình song song → thời gian wall-clock dưới tải chung,
  **không phải benchmark sạch**.

## Chạy lại BART fidelity trên split của notebook

Chạy lại BART fidelity trên đúng replay seed-99 gốc với split của notebook tác giả
(`test_size=0.4, random_state=10`, **không** stratify) để BART và baseline chung test rows.
(Bản chạy gốc của nhóm dùng split có phân tầng, nên test rows của BART khác test rows
của baseline tính lại theo notebook.)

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

Số liệu machine-readable: `seed99/bart_fidelity_unstratified.json` +
`seed99/baselines_unstratified.json`.

## Sự cố trong lúc chạy (ghi để lần sau tránh)

- VM restart 3 lần trong lúc chạy (16:42, 18:45, 20:44 UTC); mỗi lần kill orchestrator.
  Orchestrator resume được từ marker + file JSON đã có nên không mất kết quả, chỉ mất thời gian.
  Sau mỗi restart, R biến mất khỏi `/usr/lib/R` và phải đợi apt replay cài lại (5–20 phút);
  relaunch sớm dính lỗi `libR.so: cannot open shared object file`.
- Một lần child BART chết SIGBUS (rc=-7) khi RAM khả dụng chỉ ~325 MB (các tiến trình
  BART song song, mỗi process ~1–2,2 GB RSS). Đợi RAM thoáng (>1,1 GB free) rồi relaunch thì chạy được.

## Danh sách file (trong repo)

- `README.md` — file này.
- `seed99/bart_fidelity_unstratified.json` — BART fidelity trên split không phân tầng.
- `seed99/baselines_unstratified.json` — LR/DT baseline trên cùng split + valid mask.

Bằng chứng đầy đủ (script, log, replay, checkpoint) nằm ở thư mục làm
việc cục bộ của nhóm.
