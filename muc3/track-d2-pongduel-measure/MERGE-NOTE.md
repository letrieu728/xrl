# MERGE NOTE — PongDuel (Track D, Mục 3 CausalXRL)

Ngày: 2026-11-22. Trạng thái: **Track D HOÀN TẤT.** Văn bản dưới đây đã sẵn sàng để
chép vào Mục 3 khi Triệu duyệt merge. Nguồn: `~/workspace/xrl-muc3-fixes/`
(`track-d-pongduel-classification/` vòng 1 + `track-d2-pongduel-measure/` vòng 2 +
hoàn thiện). Không ghi đè file Mục 3 gốc; merge note này chỉ là văn bản chuẩn bị.

---

## 1. Đoạn giải thích cơ chế — vì sao không có số fidelity theo đúng protocol của paper

> **PongDuel — fidelity theo protocol của paper không đo được.** Theo §5.1.1 của
> paper, một dòng chỉ được tính là *valid* khi mô hình nhân quả cục bộ của nó có
> **hơn một** local cause ngoài chính action. Trên toàn bộ 74.444 transition
> (200 episode, heuristic policy, seed 99) của nhóm: **59.050 dòng có 0 local
> cause, 15.394 dòng có đúng 1 local cause, 0 dòng có hơn 1** — tập valid rỗng.
> Cột duy nhất từng locally active là cột 0 (`agent1_row`). Trong đồ thị toàn cục
> 53 cạnh đã học, node action chỉ có đúng một cha ngoài tự thân là cột 0, nên số
> local cause tối đa mỗi dòng là 1 — tập valid rỗng là hệ quả tất yếu của đồ thị
> đã học, không phải do thiếu dữ liệu hay do chi phí tính toán. Mọi biến thể đã
> thử (HTE-90%, ATE-95%) đều cho tập valid rỗng. Đây là cùng cơ chế như MicroRTS
> (action chỉ có 1 global cause duy nhất), không phải lỗi của mô hình: mô hình
> BART dự đoán action tốt (xem số group-defined dưới đây), chỉ protocol đo của
> paper không áp dụng được cho đồ thị này.

**Bổ sung từ vòng hoàn thiện (22/11):** kiểm chứng HTE-95% theo cụm rất nhạy
với realisation của BART — refit lại SCM action một lần nữa (cùng dữ liệu, cùng
split, code `refit_ci` của vòng 2) cho tập cause HTE-95% là **[0]**, trong khi
lần refit ở vòng 2 cho **[]** (cột 0 trượt vì biên dưới cụm 7 là −0,177, lần lặp
lại là +0,392). Vì vậy **không được đọc tập cause rỗng của vòng 2 như "đồ thị
không có cause"**; đồ thị đã lưu (cha của action = [0]) vẫn đứng, và kết luận
"tập valid rỗng" không đổi — dù HTE-95% khôi phục [0], số cause ngoài tự thân
tối đa vẫn là 1 (< 2 theo quy tắc valid).

## 2. Số fidelity group-defined (số chính để báo cáo cho PongDuel)

> **Số fidelity PongDuel của nhóm (GROUP-DEFINED — không phải metric của paper,
> không so sánh với Table 1): 92,51% accuracy / 92,47% weighted-F1 / 84,10%
> macro-F1** (n_test = 29.778). Định nghĩa: one-vs-rest regression BART cho mỗi
> class joint action (9 class), trên toàn bộ vector state + action_t, repo
> defaults của tác giả, split 60/40 stratified, seed 10, trên replay heuristic
> 200 episode / 74.444 transition (seed 99). Dự đoán bằng plain argmax trên 9
> score; cả 9 class đều được dự đoán; majority class 46,75%.

**Bằng chứng ổn định (vòng hoàn thiện 22/11):** chạy lại cùng thiết kế với
split seed 42 cho **92,22% accuracy / 92,18% weighted-F1 / 83,94% macro-F1**
(n_test = 29.778) — lệch seed 10 dưới 0,3 điểm phần trăm ở cả ba chỉ số; F1
từng class đông lệch ≤ 0,62 điểm phần trăm, chỉ các class hiếm (n_test 134–343)
dao động vài điểm phần trăm như kỳ vọng nhiễu mẫu nhỏ. Số seed 10 giữ làm số
chính; seed 42 chỉ là bằng chứng ổn định, không cherry-pick.

**So sánh nội bộ (cùng metric group-defined, cùng thiết kế):** CartPole
**95,87% / 95,87% / 95,87%** (n = 2.446) > PongDuel **92,51% / 92,47% /
84,10%** > LunarLander **83,41% / 82,63% / 69,18%** (n = 2.953). PongDuel
đứng giữa — mô hình không kém bất thường. MicroRTS không tính được metric này
(action là đối tượng có cấu trúc, không phải tập rời rạc nhỏ).

## 3. Giải thích #Rep = 12

> Paper Table 1 ghi PongDuel #Rep = 12, trong khi nhóm học 21 target (20 state
> + action). 12 là số **tên representation state phân biệt** trong
> `feature_names` của notebook ví dụ: tên bóng lặp 2 lần theo góc nhìn của 2
> agent (cột bóng agent1 2–9 bằng đúng từng phần tử cột bóng agent2 12–19),
> cột 1 và 11 là hằng số. Cấu trúc 21-target của Mục 3 giữ nguyên, không đổi.

## 4. Chẩn đoán notebook-literal (chú thích, KHÔNG phải số chính)

> Chú thích: chạy đúng chữ code tác giả (local model + prior fallback) trên dữ
> liệu này chỉ cho **47,45% accuracy / 31,35% weighted-F1 / 8,87% macro-F1**
> (seed 42: 47,40% / 31,22% / 8,73%) — vì chỉ 6.209/29.778 dòng (20,9%) có cột
> 0 active, 23.569 dòng (79,1%) rơi về prior, và 99,2% dự đoán là class 0.
> Con số này chứng minh aggregation + prior fallback của notebook phá tín hiệu
> khi local activity thưa; nó không phản ánh chất lượng mô hình (92,51% ở trên).

## 5. NHỮNG ĐIỀU KHÔNG BAO GIỜ ĐƯỢC VIẾT

- **Không** so sánh số group-defined 92,51% với Table 1 của paper (90,2/90,7)
  như thể nhóm tái tạo được số đó — hai metric khác nhau về định nghĩa.
- **Không** dùng số relaxed-valid (93,03% acc / 90,90% wF1, nới valid >1 → ≥1)
  làm số chính — tập đó 89% là class 0, các class 3–8 có F1 = 0, không tin cậy.
- **Không** dùng số pilot vòng 1 trên 5.000 dòng (89,58%/89,47%) làm số chính —
  đã có số full-data 92,51%.
- **Không** trình bày tập cause ATE [0, 3, 10, 13] như "đồ thị đúng" — đó là
  biến thể lệch protocol, chỉ dùng để chẩn đoán.
- **Không** đọc tập cause HTE-95% rỗng của vòng 2 như "đồ thị không có cause"
  — refit lặp lại cho [0]; đó là nhiễu realisation (xem §1).
- **Không** ghi số này là "fidelity theo paper" hay "đã khớp paper" ở bất kỳ đâu.

## 6. Nguồn / provenance (để đối chiếu khi merge)

- Vòng 1: `track-d-pongduel-classification/REPORT.md`, `DESIGN.md`,
  `PROVENANCE.md` (manifest 39/39 OK).
- Vòng 2: `track-d2-pongduel-measure/REPORT.md`, `PROVENANCE.md`;
  all-rows seed 10: `results/all-rows/aggregate.json` (acc 0,92515 / wF1
  0,92465 / macro-F1 0,84104; n_test 29.778); relaxed-valid:
  `results/relaxed-valid/aggregate.json`; cross-env:
  `results/cross-env/{cartpole,lunarlander}/aggregate.json`; cơ chế:
  `results/mechanism.json` (0 cause: 59.050; 1 cause: 15.394; >1: 0).
- Hoàn thiện: `TRACK_D_COMPLETION.md`; seed 42:
  `results/seed42/aggregate.json` (acc 0,9222 / wF1 0,9218 / macro-F1 0,8394;
  notebook-literal 0,4740 / 0,3122 / 0,0873); refit lặp lại:
  `results/refit_ci_repeat/summary.json` (HTE-95% [0]; HTE-90% [0, 14, 20];
  ATE-95% [0, 10, 13, 20]).
- Manifest: `track-d2-pongduel-measure/MANIFEST.sha256` — 159/159 OK (đã
  kiểm chứng lại 22/11); `track-d-pongduel-classification/MANIFEST.sha256` —
  39/39 OK. Không file nào trong `~/workspace/xrl-audit/repo/muc3/` bị sửa
  (0 file đổi mtime sau 2026-11-21 22:37).
- Chi phí: CPU-only, $0, không Modal, không API trả phí. Không chạy lại
  full BART structure PongDuel (nằm ngoài phạm vi hoàn thiện Track D).
