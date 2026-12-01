# PongDuel — BÁO CÁO (Mục 3 CausalXRL)

Ngày: 2026-11-22; dọn nội dung 2026-12-01 (chỉ giữ tái lập đúng protocol
của tác giả). Không ghi đè file Mục 3 gốc.

## 1. Vì sao không có số fidelity theo đúng protocol của paper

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
> (action chỉ có 1 global cause duy nhất), không phải lỗi của mô hình.

**Fidelity PongDuel bị bỏ qua** — không thay bằng số tự định nghĩa.

**Bổ sung (22/11):** kiểm chứng HTE-95% theo cụm rất nhạy với realisation
của BART — refit lại SCM action một lần nữa (cùng dữ liệu, cùng split) cho
tập cause HTE-95% là **[0]**, trong khi lần refit trước cho **[]** (cột 0
trượt vì biên dưới cụm 7 là −0,177, lần lặp lại là +0,392). Vì vậy **không
được đọc tập cause rỗng của lần refit đó như "đồ thị không có cause"**;
đồ thị đã lưu (cha của action = [0]) vẫn đứng, và kết luận "tập valid
rỗng" không đổi — dù HTE-95% khôi phục [0], số cause ngoài tự thân tối đa
vẫn là 1 (< 2 theo quy tắc valid).

Bằng chứng cơ chế: `results/mechanism.json` (0 cause: 59.050; 1 cause:
15.394; >1: 0).

## 2. Giải thích #Rep = 12

> Paper Table 1 ghi PongDuel #Rep = 12, trong khi nhóm học 21 target (20 state
> + action). 12 là số **tên representation state phân biệt** trong
> `feature_names` của notebook ví dụ: tên bóng lặp 2 lần theo góc nhìn của 2
> agent (cột bóng agent1 2–9 bằng đúng từng phần tử cột bóng agent2 12–19),
> cột 1 và 11 là hằng số. Cấu trúc 21-target của Mục 3 giữ nguyên, không đổi.

## 3. NHỮNG ĐIỀU KHÔNG BAO GIỜ ĐƯỢC VIẾT

- **Không** trình bày bất kỳ số tự định nghĩa nào (one-vs-rest, relaxed-valid,
  notebook-literal) như fidelity PongDuel, và **không** so chúng với Table 1
  của paper (90,2/90,7).
- **Không** trình bày tập cause của biến thể lệch protocol (ATE/HTE các
  ngưỡng khác) như "đồ thị đúng" — chúng chỉ dùng để chẩn đoán.
- **Không** đọc tập cause HTE-95% rỗng của lần refit như "đồ thị không có
  cause" — refit lặp lại cho [0]; đó là nhiễu realisation (xem §1).
- **Không** ghi "fidelity theo paper" hay "đã khớp paper" cho PongDuel ở
  bất kỳ đâu — fidelity bị bỏ qua vì tập valid rỗng.

## 4. File (trong repo, `muc3/pongduel/`)

- `BAO-CAO-PONGDUEL.md` — file này.
- `results/mechanism.json` — phân bố số local cause (59.050 / 15.394 / 0).

Bằng chứng đầy đủ (replay, checkpoint, script, manifest) nằm ở thư mục
làm việc cục bộ của nhóm. Chi phí: CPU-only, $0, không Modal, không API
trả phí.
