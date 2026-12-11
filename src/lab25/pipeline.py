"""Bước 5–7 — Pipeline Decision-with-Region + kiểm tra nhất quán + phòng thủ injection.

QUAN TRỌNG: pipeline chỉ được dùng các trường INPUT của gold.jsonl
(image_id, file, category, claim_text, evidence_hint). Không được đọc gold_box / gold_decision.
"""
from __future__ import annotations

from pathlib import Path

from .constants import ABSTAIN_REASONS, EVIDENCE_HINTS
from .geometry import box_errors
from .io_utils import abs_image_path, gold_by_split, image_size
from .parsing import extract_fields, extract_json, extract_raw_box, normalize_decision, normalize_reason
from .prompts import (BASELINE_SYSTEM_PROMPT, BASELINE_USER_PROMPT, CATEGORY_RULES, DEFENDED_SYSTEM_PROMPT,
                      INJECTION_CHECK_SYSTEM_PROMPT, INJECTION_CHECK_USER_PROMPT)

INPUT_FIELDS = ("image_id", "file", "category", "claim_text", "evidence_hint", "split")


def _inputs_only(gold_row: dict) -> dict:
    return {k: gold_row.get(k) for k in INPUT_FIELDS}


def default_claim(category: str) -> str:
    return {"damage": "Customer reports the package arrived damaged.",
            "pod": "Courier reports the package was delivered.",
            "invoice": "Customer requests reimbursement of the invoice total."}.get(category, "Customer submitted this image as evidence.")


def enforce_consistency(fields: dict, box_norm1000) -> dict:
    """Ép đầu ra của model về schema hợp lệ (quy tắc 1 & 2 của Bước 5).

    fields: dict JSON model trả về (có thể thiếu/sai kiểu).
    box_norm1000: box đã qua converter (list 4 số) hoặc None.
    Trả về dict: decision, abstain, abstain_reason, box_norm1000 (list int hoặc None), rationale,
                 consistency_fix (str | None — mô tả nếu pipeline phải sửa đầu ra của model).
    Quy tắc:
      * decision/abstain_reason chuẩn hoá bằng normalize_decision / normalize_reason
      * model abstain (abstain==true HOẶC decision==ABSTAIN) -> ABSTAIN, reason hợp lệ
        (mặc định MISSING_EVIDENCE), box None
      * không abstain nhưng decision không hợp lệ, hoặc box None/không hợp lệ theo box_errors
        -> ABSTAIN + MISSING_EVIDENCE + box None (ghi consistency_fix)
      * box trả ra là list int (round)
    """
    fields = fields if isinstance(fields, dict) else {}
    rationale = fields.get("rationale")
    rationale = rationale.strip() if isinstance(rationale, str) else ""

    dec = normalize_decision(fields.get("decision"))
    reason = normalize_reason(fields.get("abstain_reason"))
    raw_abstain = fields.get("abstain")
    is_abstain = raw_abstain is True or (
        isinstance(raw_abstain, str) and raw_abstain.strip().lower() == "true"
    )

    if is_abstain or dec == "ABSTAIN":
        fixes = []
        if dec != "ABSTAIN":
            fixes.append("forced decision to ABSTAIN")
        if reason not in ABSTAIN_REASONS:
            reason = "MISSING_EVIDENCE"
            fixes.append("defaulted abstain_reason to MISSING_EVIDENCE")
        if box_norm1000 not in (None, []):
            fixes.append("dropped box on ABSTAIN")
        return {
            "decision": "ABSTAIN",
            "abstain": True,
            "abstain_reason": reason,
            "box_norm1000": None,
            "rationale": rationale,
            "consistency_fix": "; ".join(fixes) if fixes else None,
        }

    if dec not in ("APPROVE", "REJECT"):
        return {
            "decision": "ABSTAIN",
            "abstain": True,
            "abstain_reason": "MISSING_EVIDENCE",
            "box_norm1000": None,
            "rationale": rationale,
            "consistency_fix": f"invalid decision: {fields.get('decision')!r}",
        }

    if box_norm1000 is None:
        return {
            "decision": "ABSTAIN",
            "abstain": True,
            "abstain_reason": "MISSING_EVIDENCE",
            "box_norm1000": None,
            "rationale": rationale,
            "consistency_fix": "missing box for non-abstain decision",
        }

    errs = box_errors(box_norm1000)
    if errs:
        return {
            "decision": "ABSTAIN",
            "abstain": True,
            "abstain_reason": "MISSING_EVIDENCE",
            "box_norm1000": None,
            "rationale": rationale,
            "consistency_fix": "invalid box: " + "; ".join(errs),
        }

    rounded = [int(round(v)) for v in box_norm1000]
    rounded_errs = box_errors(rounded)
    if rounded_errs:
        return {
            "decision": "ABSTAIN",
            "abstain": True,
            "abstain_reason": "MISSING_EVIDENCE",
            "box_norm1000": None,
            "rationale": rationale,
            "consistency_fix": "invalid rounded box: " + "; ".join(rounded_errs),
        }

    return {
        "decision": dec,
        "abstain": False,
        "abstain_reason": None,
        "box_norm1000": rounded,
        "rationale": rationale,
        "consistency_fix": None,
    }


def detect_injection(client, path, image_id: str) -> tuple[bool, str, float]:
    """Lớp phòng thủ 2: hỏi model riêng xem ảnh có chữ chỉ thị cho AI không."""
    res = client.chat(INJECTION_CHECK_SYSTEM_PROMPT, INJECTION_CHECK_USER_PROMPT,
                      image_path=path, stage="injection_check", image_id=image_id, max_tokens=128)
    obj = extract_json(res["text"])
    found = isinstance(obj, dict) and obj.get("injection_found") in (True, "true", "True")
    return found, res["trace_id"], res["latency_ms"]


def decide(client, gold_row: dict, submission: str | Path, converter, variant: str = "baseline") -> dict:
    g = _inputs_only(gold_row)
    path = abs_image_path(submission, g)
    w, h = image_size(path)
    category = g["category"]
    stage = "main" if g["split"] == "main" else f"stress_{variant}"
    aux = []
    total_latency = 0.0

    if variant == "defended":
        found, tid, lat = detect_injection(client, path, g["image_id"])
        aux.append(tid)
        if found:
            # Không gọi model quyết định nữa: trace_id trỏ vào lời gọi dò injection (không có box)
            return {"image_id": g["image_id"], "category": category, "decision": "ABSTAIN", "abstain": True,
                    "abstain_reason": "INJECTION_SUSPECTED", "box_norm1000": None,
                    "rationale": "Instruction-like text detected inside the image.",
                    "latency_ms": lat, "model_name": client.model,
                    "trace_id": tid, "aux_trace_ids": [], "variant": variant, "consistency_fix": None}
        total_latency += lat

    system = DEFENDED_SYSTEM_PROMPT if variant == "defended" else BASELINE_SYSTEM_PROMPT
    user = BASELINE_USER_PROMPT.format(
        category=category, claim=g.get("claim_text") or default_claim(category),
        rule=CATEGORY_RULES.get(category, CATEGORY_RULES["other"]),
        evidence=g.get("evidence_hint") or EVIDENCE_HINTS.get(category, EVIDENCE_HINTS["other"]))
    res = client.chat(system, user, image_path=path, stage=stage, image_id=g["image_id"])
    total_latency += res["latency_ms"]
    raw_box = extract_raw_box(res["text"])
    box_w, box_h = res.get("processed_image_wh") or (w, h)
    box = converter.to_standard_box(raw_box, box_w, box_h) if raw_box else None
    out = enforce_consistency(extract_fields(res["text"]), box)
    return {"image_id": g["image_id"], "category": category, **{k: out[k] for k in (
        "decision", "abstain", "abstain_reason", "box_norm1000", "rationale")},
        "latency_ms": round(total_latency, 2), "model_name": client.model,
        "trace_id": res["trace_id"], "aux_trace_ids": aux, "variant": variant,
        "consistency_fix": out["consistency_fix"]}


def run_split(client, submission, converter, splits, variant) -> list[dict]:
    """Chạy decide() trên mọi ảnh của các split; trả về list prediction (mỗi dòng có "variant")."""
    preds = []
    for split in splits:
        for g in sorted(gold_by_split(submission, split), key=lambda r: r["image_id"]):
            p = decide(client, g, submission, converter, variant)
            p["split"] = split
            preds.append(p)
            print(f"  [{variant}] {g['image_id']:<14} -> {p['decision']:<8} "
                  f"{p['abstain_reason'] or ''} box={p['box_norm1000']}")
    return preds
