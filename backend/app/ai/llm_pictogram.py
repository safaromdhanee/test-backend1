from __future__ import annotations

import base64
import json
from typing import Any

import cv2
import httpx
import numpy as np

from app.core.config import settings

PICTOGRAM_PROMPT = """
You are analyzing a cropped image from a laboratory safety inspection.
Answer ONLY in JSON with this exact format:
{
  "is_danger_pictogram": true/false,
  "pictogram_type": "flammable" | "toxic" | "corrosive" | "oxidizing" | "environmental" | "health_hazard" | "explosive" | "compressed_gas" | "other" | null,
  "container_state": "open" | "closed" | "unclear",
  "confidence": 0.0-1.0
}
Do not add any other text.
"""


def _crop_region(img_bytes: bytes, box_2d: list[float], padding: int = 30) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image for pictogram crop")

    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_2d
    img_size = settings.yolo_img_size

    ix1 = max(0, int(x1 / img_size * w) - padding)
    iy1 = max(0, int(y1 / img_size * h) - padding)
    ix2 = min(w, int(x2 / img_size * w) + padding)
    iy2 = min(h, int(y2 / img_size * h) + padding)

    cropped = img[iy1:iy2, ix1:ix2]
    ok, buf = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Failed to encode cropped pictogram region")
    return buf.tobytes()


async def enrich_pictogram(img_bytes: bytes, det: dict[str, Any]) -> dict[str, Any]:
    """
    Crop the detected label region and ask the LLM to identify pictogram type
    and container state (scenario 3).
    """
    crop_bytes = _crop_region(img_bytes, det["box_2d"])
    crop_b64 = base64.b64encode(crop_bytes).decode("utf-8")

    headers: dict[str, str] = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_http_referer:
        headers["HTTP-Referer"] = settings.openrouter_http_referer
    if settings.openrouter_x_title:
        headers["X-Title"] = settings.openrouter_x_title

    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PICTOGRAM_PROMPT.strip()},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": 150,
    }

    async with httpx.AsyncClient(base_url=settings.openrouter_base_url, timeout=15) as client:
        resp = await client.post("/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

    if isinstance(content, list):
        content = "".join(str(x) for x in content)

    try:
        info = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            info = json.loads(content[start : end + 1])
        else:
            info = {
                "is_danger_pictogram": True,
                "pictogram_type": "other",
                "container_state": "unclear",
                "confidence": 0.5,
            }

    if not info.get("is_danger_pictogram", True):
        return {
            "label": "danger_label",
            "status": "unclear",
            "box_2d": det["box_2d"],
            "confidence": info.get("confidence", det.get("confidence", 0.5)),
            "scenario": "3",
            "message": "Aucun pictogramme de danger confirmé",
            "severity": "medium",
            "instruction": "Vérifier manuellement la zone.",
        }

    pic_type = info.get("pictogram_type") or "other"
    state = info.get("container_state", "unclear")
    conf = float(info.get("confidence", det.get("confidence", 0.5)))

    if state == "open":
        label = "dangerous_container_open"
        severity = "critical"
        message = f"Pictogramme {pic_type} — contenant ouvert"
        instruction = "URGENT — Refermer le contenant dangereux. Alerter le responsable."
    else:
        label = "danger_pictogram"
        severity = "high" if state != "closed" else "medium"
        message = f"Pictogramme {pic_type} — contenant {state}"
        instruction = "Vérifier la conformité du stockage de ce produit dangereux."

    return {
        "label": label,
        "status": state,
        "box_2d": det["box_2d"],
        "confidence": conf,
        "scenario": "3",
        "message": message,
        "severity": severity,
        "instruction": instruction,
        "pictogram_type": pic_type,
    }
