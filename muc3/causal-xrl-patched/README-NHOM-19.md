# CausalXRL — mã nguồn tác giả đã áp patch sửa lỗi của Nhóm 19

Thư mục này là bản sao mã nguồn của tác giả (repo gốc: https://github.com/yanmluk/causal-xrl, HEAD `ae9096e`) với các patch sửa lỗi của Nhóm 19 đã áp dụng. Đây là cây source đã dùng để chạy lại thực nghiệm của tác giả (Mục 3).

## Các patch đã áp dụng

Chi tiết từng patch nằm ở các file `.patch` tại thư mục cha (`muc3/`):

- `../xrl-counterfactual-fix.patch` — sửa `counterfactual()` trong `cxrl/lib/xrl/xrl.py` (bản gốc lỗi AttributeError khi gọi).
- `../xrl-multiclass-fix.patch` — sửa phần phân loại đa lớp.
- `../stratvis-fix.patch` — sửa 22 import `stratvis.` trong phần MicroRTS.
- `../dashboard-fix.patch`, `../dashboard-local-causal-fix.patch` — sửa dashboard MicroRTS.

## File nhị phân không có trong thư mục này

Cơ chế đẩy snapshot chỉ nhận file text UTF-8, và GitHub giới hạn 100 MB/file, nên các file sau được giữ ở máy local của nhóm, không đẩy lên:

- `cxrl_microRTS/lib/gym_microrts_rl/trained_models/ppo_gridnet_coacai/agent-3.pt` (21 MB) — checkpoint PPO của tác giả, lấy từ repo công khai gym-microrts-paper; SHA-256 `ad21e903f7ced10aa172d41abb2ab9859e54c6082214efbeaffc47916ae660db` (trùng byte với bản tác giả gửi qua email 30/11/2026). Script kiểm chứng: `../scripts/verify_agent3_checkpoint.py`.
- `cxrl_microRTS/data/scm500_hte.pickle` (361 MB — vượt giới hạn GitHub), `scaler500_hte.pickle`, `ep_play_front_data.npz`, `strategy_state_epwt.npz` — dữ liệu/mô hình đã huấn luyện.
- `cxrl_microRTS/static/favicon.ico`, `white.png`, `vendor/jquery/0011012.pdf` — tài nguyên tĩnh nhị phân.

`map_path.txt` cũng không đẩy lên (chứa đường dẫn tuyệt đối theo máy). Khi chạy, tự tạo file này trỏ tới thư mục maps của gym_microrts, ví dụ `.../gym_microrts/microrts/maps/16x16`.
