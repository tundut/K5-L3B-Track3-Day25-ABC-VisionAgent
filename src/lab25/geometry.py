"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = area_a + area_b - inter
    return min(1.0, max(0.0, inter / union))


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box phải là list 4 số"]
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return [f"giá trị box không hợp lệ: {v!r}"]
    x1, y1, x2, y2 = map(float, box)
    errors = []
    if not (0 <= x1 < x2 <= 1000):
        errors.append(f"cần 0 <= xmin < xmax <= 1000, nhận {x1}, {x2}")
    if not (0 <= y1 < y2 <= 1000):
        errors.append(f"cần 0 <= ymin < ymax <= 1000, nhận {y1}, {y2}")
    if not errors:
        area = box_area_ratio(box)
        if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
            errors.append(f"tỉ lệ diện tích {area:.4f} ngoài ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction phải là dict"]
    errors = []
    for key in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(key), str) or not pred.get(key):
            errors.append(f"{key} phải là str")
    latency = pred.get("latency_ms")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not latency > 0:
        errors.append("latency_ms phải > 0")

    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if not isinstance(abstain, bool):
        errors.append("abstain phải là bool")
    elif abstain:
        if decision != "ABSTAIN":
            errors.append("abstain=true nhưng decision != ABSTAIN")
        if reason not in ABSTAIN_REASONS:
            errors.append(f"abstain_reason không hợp lệ: {reason!r}")
        if box not in (None, []):
            errors.append("abstain=true nhưng vẫn có box")
    else:
        if decision not in DECISIONS or decision == "ABSTAIN":
            errors.append(f"decision không hợp lệ khi không abstain: {decision!r}")
        if reason is not None:
            errors.append("abstain=false nhưng có abstain_reason")
        if box is None:
            errors.append("abstain=false nhưng thiếu box")
        else:
            errors.extend(box_errors(box))
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
