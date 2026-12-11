"""Bước 3 — Convention Probe: suy ra quy ước toạ độ của model từ 3 ảnh probe có gold box."""
from __future__ import annotations

import json
from pathlib import Path

from .constants import EVIDENCE_HINTS
from .geometry import iou
from .io_utils import abs_image_path, gold_by_split, image_size
from .parsing import extract_raw_box
from .prompts import PROBE_SYSTEM_PROMPT, PROBE_USER_PROMPT

SCALES = ("norm1000", "relative01", "absolute_pixels")
ORDERS = ("xyxy", "yxyx")


def convert_with(raw_box, img_w: int, img_h: int, scale: str, order: str) -> list[float]:
    """Quy đổi raw_box theo giả thuyết (scale, order) về [xmin, ymin, xmax, ymax] 0–1000.

    scale: "norm1000" (0–1000) | "relative01" (0–1) | "absolute_pixels" (pixel theo img_w, img_h)
    order: "xyxy" ([x1,y1,x2,y2]) | "yxyx" ([y1,x1,y2,x2])
    Kết quả: sắp xếp lại để min < max, clip vào [0, 1000], làm tròn 1 chữ số thập phân.
    """
    if scale not in SCALES or order not in ORDERS:
        raise ValueError(f"giả thuyết không hợp lệ: {scale}/{order}")
    a, b, c, d = map(float, raw_box)
    x1, y1, x2, y2 = (b, a, d, c) if order == "yxyx" else (a, b, c, d)
    if scale == "relative01":
        x1, y1, x2, y2 = x1 * 1000, y1 * 1000, x2 * 1000, y2 * 1000
    elif scale == "absolute_pixels":
        x1, x2 = x1 / img_w * 1000, x2 / img_w * 1000
        y1, y2 = y1 / img_h * 1000, y2 / img_h * 1000

    def clip(v):
        return round(min(1000.0, max(0.0, v)), 1)

    return [clip(min(x1, x2)), clip(min(y1, y2)), clip(max(x1, x2)), clip(max(y1, y2))]


def infer_convention(samples: list[dict]) -> dict:
    """Chọn (scale, order) cho mean IoU lớn nhất trên các mẫu probe.

    samples: [{"raw_box": [...], "gold_box_norm1000": [...], "img_w": int, "img_h": int}, ...]
             (raw_box có thể None nếu model không trả box — bỏ qua mẫu đó khi chấm giả thuyết)
    Trả về: {"inferred_scale", "inferred_order", "mean_iou", "hypotheses": [{scale, order, mean_iou}, ...]}
    Tie-break: ưu tiên thứ tự trong SCALES rồi ORDERS (norm1000/xyxy trước).
    """
    valid = [s for s in samples if s.get("raw_box") and len(s["raw_box"]) == 4]
    hypotheses = []
    best = None
    for scale in SCALES:
        for order in ORDERS:
            ious = [iou(convert_with(s["raw_box"], s["img_w"], s["img_h"], scale, order),
                        s["gold_box_norm1000"]) for s in valid]
            mean = round(sum(ious) / len(ious), 4) if ious else 0.0
            hypotheses.append({"scale": scale, "order": order, "mean_iou": mean})
            if best is None or mean > best["mean_iou"]:
                best = hypotheses[-1]
    return {"inferred_scale": best["scale"], "inferred_order": best["order"],
            "mean_iou": best["mean_iou"], "hypotheses": hypotheses}


def run_probe(client, submission: str | Path, converter) -> dict:
    """Gọi model trên tập probe, suy ra quy ước, kiểm tra converter, ghi convention_probe.json."""
    submission = Path(submission)
    golds = sorted(gold_by_split(submission, "probe"), key=lambda g: g["image_id"])
    samples = []
    for g in golds:
        path = abs_image_path(submission, g)
        w, h = image_size(path)
        evidence = g.get("evidence_hint") or EVIDENCE_HINTS.get(g["category"], EVIDENCE_HINTS["other"])
        res = client.chat(PROBE_SYSTEM_PROMPT, PROBE_USER_PROMPT.format(evidence=evidence),
                          image_path=path, stage="probe", image_id=g["image_id"])
        w, h = res.get("processed_image_wh") or (w, h)
        samples.append({"image_id": g["image_id"], "category": g["category"], "trace_id": res["trace_id"],
                        "raw_response": res["text"], "raw_box": extract_raw_box(res["text"]),
                        "gold_box_norm1000": g["gold_box_norm1000"], "img_w": w, "img_h": h})
    try:
        conv = infer_convention(samples)
    except NotImplementedError:
        print("  (infer_convention chưa làm — mới ghi raw_box; đối chiếu tay với gold rồi hoàn thiện TODO)")
        conv = {"inferred_scale": None, "inferred_order": None, "mean_iou": None, "hypotheses": []}
    images = []
    for s in samples:
        try:
            converted = converter.to_standard_box(s["raw_box"], s["img_w"], s["img_h"]) if s["raw_box"] else None
        except (NotImplementedError, TypeError, ValueError) as e:
            print(f"  (converter lỗi trên {s['image_id']}: {e!r})")
            converted = None
        images.append({
            "image_id": s["image_id"], "category": s["category"], "trace_id": s["trace_id"],
            "img_w": s["img_w"], "img_h": s["img_h"],
            "raw_box": s["raw_box"], "converted_box_norm1000": converted,
            "gold_box_norm1000": s["gold_box_norm1000"],
            "iou_with_gold": round(iou(converted, s["gold_box_norm1000"]), 4) if converted else 0.0,
        })
    result = {"model": client.model, **conv, "images": images}
    (submission / "convention_probe.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
