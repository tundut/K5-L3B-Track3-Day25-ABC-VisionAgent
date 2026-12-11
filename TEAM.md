# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** ABC (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** TODO (ghi đúng mã level/lớp do coach công bố, áp dụng cả L3 và L4)
- **Link repo nhóm:** TODO

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Phan Tuấn Đức | 2A202603818 | Infra & Sweep Lead | Host endpoint, chạy token sweep và đánh giá abstention/injection; viết mục 3 và đóng góp số liệu mục 5–6. |
| 2 | Huỳnh Văn Cường | 2A202603866 | Data & Probe Lead | Thu thập/ẩn danh ảnh BYOD, gán nhãn; làm geometry, wilson_ci, probe/converter và kiểm tra dữ liệu; viết mục 1–2. |
| 3 | Cao Phạm Tân Khải | 2A202603883 | Core Pipeline Lead | Làm enforce_consistency, main/overlay, DEFENDED_SYSTEM_PROMPT và lớp dò injection; phân tích ca viết tay; viết mục 4, 6–8 và tích hợp báo cáo. |

Phần Stress Test & QA được chia theo đầu việc: Tuấn Đức chạy và ghi nhận sweep/stress; Văn Cường kiểm tra dữ liệu, nhãn và probe; Tân Khải kiểm thử pipeline/phòng thủ và tích hợp báo cáo. Cả ba cùng rà soát kết quả và báo cáo trước khi nộp. Cập nhật cùng danh sách thành viên trong `submission/group_info.json` và mục 0 của `submission/report.md`.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## HuynhVanCuong-2A202603866

- Vai trò: Data & Probe Lead.
- Phần đã làm (file / commit): `src/lab25/geometry.py` — `iou`, `box_errors`, `prediction_errors`, `wilson_ci` (commit `40f4c9d`); `src/lab25/probe.py` — `convert_with`, `infer_convention` (commit `bc15643`); chạy `run_lab.py probe` trên endpoint thật, điền `submission/converter.py`, ghi `convention_probe.json` (commit `c936691`); kiểm tra 13 ảnh và `gold.jsonl` bằng `run_lab.py check`; viết mục 1–2 của `report.md`.
- Điều đã hiểu được: cùng một box có thể bị hiểu theo nhiều quy ước (0–1000 / 0–1 / pixel, xyxy / yxyx), nên phải đo bằng probe có gold box rồi chọn giả thuyết có mean IoU cao nhất thay vì đoán theo tài liệu. Kết quả trên endpoint của nhóm là `norm1000/xyxy`. Wilson CI cho thấy với N=3 khoảng tin cậy rất rộng (2/3 cho [0.21, 0.94]), nên số liệu chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý: `probe_damage` chỉ đạt IoU 0.09 dù quy ước đúng, vì model khoanh cả thùng thay vì góc móp. Tôi tách hai nguyên nhân bằng cách so bảng 6 giả thuyết (norm1000/xyxy vượt hẳn các giả thuyết khác) và ghi rõ đây là lỗi grounding, không phải lỗi converter. Nhánh ảnh của nhóm tách ra từ trước commit code của tôi nên phải merge trước khi chạy probe, và tôi chạy `pytest` sau khi merge để chắc không vỡ pipeline.
