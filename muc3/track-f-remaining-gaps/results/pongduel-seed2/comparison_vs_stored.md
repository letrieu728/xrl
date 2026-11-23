# So sánh đồ thị PongDuel: stored (Mục 3, seed 99) vs seed 2 (Track F)

- Nguồn stored: `/home/hatch/workspace/xrl-g1d/muc3/results/pongduel/targets` (21 target, bản Mục 3 gốc; target 20 elapsed 1898,5 s khớp số đã trích trong GAPS-CLOSURE-REPORT).
- Nguồn seed 2: `/home/hatch/workspace/xrl-muc3-fixes/track-f-remaining-gaps/results/pongduel-seed2/targets` (cùng replay 74.444 cặp, một lần rút mới của `infer_causes_hte`).

## Tổng quan

- Số cạnh: stored **53** — seed 2 **52** (chênh -1).
- Cạnh chung: **47**; chỉ stored có: **6**; chỉ seed 2 có: **5**.
- **Jaccard trên tập cạnh: 0.810**.
- Target có tập cause giống hệt nhau: **14/21**.
- Tổng thời gian BART: stored 35531.2 s (9.87 h) — seed 2 17425.0 s (4.84 h).

## Node action (target 20, `encoded_action`)

- Stored: ['agent1_row']; seed 2: ['agent1_row'] — **GIỐNG HỆT**.
- Kết luận G2 về action không đổi: cha duy nhất ngoài chính nó vẫn là `agent1_row`, nên tập valid theo protocol paper vẫn rỗng về mặt cấu trúc (cần >1 local cause).

## Từng target

| # | Target | Stored | Seed 2 | Giống? | Jaccard |
|---:|---|---|---|---|---:|
| 0 | `agent1_row` | agent1_row | agent1_row, encoded_action | ✗ | 0.50 |
| 1 | `agent1_col` | — | — | ✓ | 1.00 |
| 2 | `ball_row1` | ball_row1, ball_row2, dir_SE2 | ball_row1, ball_row2 | ✗ | 0.67 |
| 3 | `ball_col1` | ball_col1, ball_col2 | ball_col1 | ✗ | 0.50 |
| 4 | `dir_NW1` | ball_col1, ball_col2, dir_NW1, dir_NW2 | ball_col1, ball_col2, dir_NW1, dir_NW2 | ✓ | 1.00 |
| 5 | `dir_W1` | dir_W1, dir_W2, encoded_action | dir_W1, dir_W2, encoded_action | ✓ | 1.00 |
| 6 | `dir_SW1` | ball_col1, ball_col2, dir_SW1, dir_SW2 | ball_col1, ball_col2, dir_SW1, dir_SW2 | ✓ | 1.00 |
| 7 | `dir_SE1` | dir_SE1, dir_SE2 | dir_SE1, dir_SE2 | ✓ | 1.00 |
| 8 | `dir_E1` | ball_col1, ball_col2, dir_E1, dir_E2 | ball_col1, ball_col2, dir_E1, dir_E2 | ✓ | 1.00 |
| 9 | `dir_NE1` | dir_NE1, dir_NE2 | dir_NE1, dir_NE2 | ✓ | 1.00 |
| 10 | `agent2_row` | agent2_row, encoded_action | agent2_row, encoded_action | ✓ | 1.00 |
| 11 | `agent2_col` | — | — | ✓ | 1.00 |
| 12 | `ball_row2` | ball_row1, ball_row2 | ball_row1, ball_row2 | ✓ | 1.00 |
| 13 | `ball_col2` | ball_col1, ball_col2 | ball_col1, ball_col2 | ✓ | 1.00 |
| 14 | `dir_NW2` | ball_col1, ball_col2, dir_NW1 | ball_col1, ball_col2, dir_NE2, dir_NW1, dir_NW2 | ✗ | 0.60 |
| 15 | `dir_W2` | dir_W1, dir_W2, encoded_action | dir_W1, dir_W2 | ✗ | 0.67 |
| 16 | `dir_SW2` | ball_col1, ball_col2, dir_SW1, dir_SW2 | ball_col1, ball_col2, dir_SW1, dir_SW2 | ✓ | 1.00 |
| 17 | `dir_SE2` | dir_SE2, encoded_action | dir_SE1, dir_SE2 | ✗ | 0.33 |
| 18 | `dir_E2` | ball_col1, ball_col2, dir_E1, dir_E2, encoded_action | ball_col1, ball_col2, dir_E1, dir_E2, encoded_action | ✓ | 1.00 |
| 19 | `dir_NE2` | ball_col2, dir_NE1, dir_NE2, encoded_action | dir_NE1, dir_NE2, dir_NW1 | ✗ | 0.40 |
| 20 | `encoded_action` | agent1_row | agent1_row | ✓ | 1.00 |

## Cạnh chỉ một bên có

Chỉ stored có (6): `ball_col2 -> ball_col1`, `ball_col2 -> dir_NE2`, `dir_SE2 -> ball_row1`, `encoded_action -> dir_NE2`, `encoded_action -> dir_SE2`, `encoded_action -> dir_W2`

Chỉ seed 2 có (5): `dir_NE2 -> dir_NW2`, `dir_NW1 -> dir_NE2`, `dir_NW2 -> dir_NW2`, `dir_SE1 -> dir_SE2`, `encoded_action -> agent1_row`

## Đọc kết quả thế nào

- Hai lần chạy cùng dữ liệu nhưng khác lần rút (split không seed trong `infer_causes_hte`), nên chênh lệch cạnh là nhiễu refit + nhiễu lần rút — không phải đồ thị 'sai'. Jaccard cho biết mức ổn định của đồ thị toàn cục PongDuel qua hai lần rút độc lập.
- Điểm quan trọng nhất cho G2: causes của action giống hệt nhau, nên kết luận NO-GO của Track D (tập valid rỗng về mặt cấu trúc) đứng vững qua seed 2.
