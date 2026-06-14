from __future__ import annotations

import base64
from typing import Any

from app.ai import rule_engine
from app.ai.llm_pictogram import enrich_pictogram
from app.ai.yolo_detector import detector as yolo_detector
from app.core.config import settings
from app.services.vision_service import analyze_image_base64

INSTRUCTION_FALLBACK = "Identifier le produit. Vérifier la conformité du stockage."


def _strip_for_api(anomaly: dict[str, Any]) -> dict[str, Any]:
    """Keep fields compatible with Detection schema; extra fields stored if model allows."""
    return {
        "label": anomaly["label"],
        "status": anomaly.get("status"),
        "box_2d": anomaly["box_2d"],
        "confidence": anomaly.get("confidence"),
        "scenario": anomaly.get("scenario"),
        "message": anomaly.get("message"),
        "severity": anomaly.get("severity"),
        "instruction": anomaly.get("instruction"),
        "pictogram_type": anomaly.get("pictogram_type"),
    }


async def _enrich_danger_labels(
    img_bytes: bytes,
    raw_detections: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not settings.openrouter_api_key:
        return anomalies

    pictogram_labels = {"die", "fire", "hurt", "warning", "cross", "safety", "traffic"}
    danger_dets = [d for d in raw_detections if d["label"] in pictogram_labels]
    if not danger_dets:
        return anomalies

    result = [a for a in anomalies if a["label"] not in pictogram_labels]

    for det in danger_dets:
        try:
            enriched = await enrich_pictogram(img_bytes, det)
            result.append(enriched)
        except Exception as exc:
            print(f"[hybrid_detector] LLM pictogram enrichment failed: {exc}")
            result.append(
                {
                    "label": det["label"],
                    "status": det.get("status", "detected"),
                    "box_2d": det["box_2d"],
                    "confidence": det.get("confidence"),
                    "scenario": "3",
                    "message": det.get("message", "Pictogramme de danger détecté"),
                    "severity": "high",
                    "instruction": INSTRUCTION_FALLBACK,
                }
            )
    return result


def _ensure_640_boxes(anomaly: dict[str, Any]) -> dict[str, Any]:
    """LLM returns normalized 0..1 boxes; scale to 640px space for Unity."""
    box = anomaly.get("box_2d") or []
    if len(box) == 4 and max(box) <= 1.0:
        s = settings.yolo_img_size
        anomaly = {**anomaly, "box_2d": [box[0] * s, box[1] * s, box[2] * s, box[3] * s]}
    return anomaly


async def analyze_image(
    img_bytes: bytes,
    *,
    zone: str,
    agent_id: str,
) -> list[dict[str, Any]]:
    
    if yolo_detector.is_initialized:
        raw_detections = yolo_detector.detect(img_bytes)
        anomalies = rule_engine.evaluate(raw_detections, zone_id=zone)
        anomalies = await _enrich_danger_labels(img_bytes, raw_detections, anomalies)
        return [_strip_for_api(a) for a in anomalies]

    image_base64 = base64.b64encode(img_bytes).decode("utf-8")
    raw = await analyze_image_base64(image_base64, zone=zone, agent_id=agent_id)
    anomalies = rule_engine.evaluate(raw, zone_id=zone)
    return [_strip_for_api(_ensure_640_boxes(a)) for a in anomalies]
