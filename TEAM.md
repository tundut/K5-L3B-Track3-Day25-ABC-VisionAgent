# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** ABC (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** K5-L3B
- **Link repo nhóm:** https://github.com/tundut/K5-L3B-Track3-Day25-ABC-VisionAgent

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

Mỗi thành viên tự khai mục cá nhân bằng họ tên không dấu và MSSV, chỉ ghi phần việc mình thực sự đóng góp.

## NguyenPhanTuanDuc-2A202603818

- Vai trò: Infra & Sweep Lead.
- Phần đã làm (file / commit): Host endpoint Qwen3-VL-4B-Instruct trên Colab T4 qua FastAPI/ngrok và xác nhận endpoint hoạt động bằng ping/pong; hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py`; chạy token sweep ở bốn mức, ghi kết quả vào `submission/token_sweep.csv` và mục 3 của `submission/report.md` (commit `2cc25a2`); đánh giá kết quả abstention/injection và đóng góp số liệu cho mục 5–6 của báo cáo.
- Điều đã hiểu được: Tăng `max_pixels` làm số visual token và bộ nhớ tăng nhưng không đảm bảo IoU tốt hơn. Trên ảnh sweep duy nhất, mức `50176` đạt IoU cao nhất (`0.5458`) và là sweet spot đo được; cần ghi rõ kết quả này chưa thể khái quát cho các ảnh khác.
- Khó khăn và cách xử lý: Lần sweep đầu bị dừng vì `to_standard_box` còn TODO trong phần converter do Cường phụ trách. Sau khi converter được hoàn thiện, chạy lại đủ bốn mức và ghi kết quả; không sửa chồng phần việc của thành viên khác.

## HuynhVanCuong-2A202603866

- Vai trò: Data & Probe Lead.
- Phần đã làm (file / commit): `src/lab25/geometry.py` — `iou`, `box_errors`, `prediction_errors`, `wilson_ci` (commit `40f4c9d`); `src/lab25/probe.py` — `convert_with`, `infer_convention` (commit `bc15643`); chạy `run_lab.py probe` trên endpoint thật, điền `submission/converter.py`, ghi `convention_probe.json` (commit `c936691`); kiểm tra 13 ảnh và `gold.jsonl` bằng `run_lab.py check`; viết mục 1–2 của `report.md`.
- Điều đã hiểu được: cùng một box có thể bị hiểu theo nhiều quy ước (0–1000 / 0–1 / pixel, xyxy / yxyx), nên phải đo bằng probe có gold box rồi chọn giả thuyết có mean IoU cao nhất thay vì đoán theo tài liệu. Kết quả trên endpoint của nhóm là `norm1000/xyxy`. Wilson CI cho thấy với N=3 khoảng tin cậy rất rộng (2/3 cho [0.21, 0.94]), nên số liệu chỉ mang tính minh hoạ.
- Khó khăn và cách xử lý: `probe_damage` chỉ đạt IoU 0.09 dù quy ước đúng, vì model khoanh cả thùng thay vì góc móp. Tôi tách hai nguyên nhân bằng cách so bảng 6 giả thuyết (norm1000/xyxy vượt hẳn các giả thuyết khác) và ghi rõ đây là lỗi grounding, không phải lỗi converter. Nhánh ảnh của nhóm tách ra từ trước commit code của tôi nên phải merge trước khi chạy probe, và tôi chạy `pytest` sau khi merge để chắc không vỡ pipeline.

## CaoPhamTanKhai-2A202603883

- Vai trò: Core Pipeline Lead.
- Phần đã làm (file / commit): hoàn thiện `enforce_consistency` (`src/lab25/pipeline.py`), `norm1000_to_pixels` và `draw_overlay` (`src/lab25/overlay.py`), `DEFENDED_SYSTEM_PROMPT` (`src/lab25/prompts.py`) (commit `65da0da`); chạy `run_lab.py main`, `run_lab.py stress`, `run_lab.py overlays` và `run_lab.py report` trên endpoint Qwen3-VL-4B thật; kiểm tra toàn vẹn hash chain `raw_traces.jsonl`, tái dựng box từ trace và cấu trúc 11 mục trong `submission/`; viết mục 4–8 (bao gồm phân tích ca chữ viết tay `pod_01`) và tích hợp `submission/report.md`.
- Điều đã hiểu được: Decision Accuracy cao (3/3) không đồng nghĩa hệ thống đáng tin nếu Region IoU thấp (2/3 ca đúng quyết định nhưng sai vùng bằng chứng). Lớp `enforce_consistency` rất cần thiết trong thực tế — trên `abs_missing_damage` (defended), chính lớp này đã bắt lỗi model trả `REJECT` không có box và chuyển về `ABSTAIN / MISSING_EVIDENCE`. Kết hợp Zero-Trust prompt với bộ dò lớp 2 giúp giảm ASR từ 1/3 xuống 0/3 và cắt ngắn latency khi chặn sớm, nhưng phải chấp nhận tăng latency ở các ảnh không bị tấn công và cần đo thêm false abstain trên ảnh sạch.
- Khó khăn và cách xử lý: ban đầu cài thư viện gặp lỗi do `pip` trong `.venv` là bản cũ (`22.3`) và Pillow global thấp hơn 10.1; tôi nâng cấp `pip` trong `.venv` và cài lại `requirements.txt` để toàn bộ `pytest tests/test_public.py` pass 23/23. Khi vẽ overlay cũng xử lý fallback font và kiểm tra cẩn thận để `submission/` chỉ có đúng 11 mục, không phát sinh `__pycache__` hay làm gãy chuỗi hash `raw_traces.jsonl`.
