from __future__ import annotations

import json
from typing import Any

import httpx

from app.core.config import settings


SYSTEM_PROMPT = (
    "You are a safety inspection vision system. "
    "Return ONLY valid JSON, no markdown, no extra text."
)


def _detection_schema_hint() -> str:
    return (
        "Return a JSON ARRAY of detections. Each detection must be an object with:\n"
        '- "label": one of "door_open", "door_closed", "window_open", "window_closed", '
        '"flask_open", "flask_closed", "bottle_open", "bottle_closed", '
        '"danger_label", "danger_pictogram", "dangerous_container_open", '
        '"exit_sign", "chair", "box", "blocked_exit_corridor"\n'
        '- "status": e.g. "open", "closed", "present", "blocking", "detected"\n'
        '- "box_2d": [x1, y1, x2, y2] normalized floats between 0 and 1\n'
        '- "confidence": number between 0 and 1\n'
        '- "scenario": "1", "2", "3", or "4"\n'
        '- optional "message": short human-readable message in French\n'
        "If nothing relevant is found, return an empty array []."
    )


def _scenario_text() -> str:
    return (
        "Detect these safety non-conformities:\n"
        "Scenario 1 — Door or window: door_open, door_closed, window_open, window_closed. scenario='1'.\n"
        "Scenario 2 — Chemical flasks/bottles: flask_open, flask_closed, bottle_open, bottle_closed. scenario='2'.\n"
        "Scenario 3 — Danger labels: danger_label, danger_pictogram, dangerous_container_open. scenario='3'.\n"
        "Scenario 4 — Evacuation: exit_sign, chair, box blocking corridor, blocked_exit_corridor. scenario='4'.\n"
    )


def normalize_box_2d(box: list[float]) -> list[float]:
    """Ensure [x1, y1, x2, y2]; convert legacy [ymin, xmin, ymax, xmax] when detected."""
    if len(box) != 4:
        return box
    a, b, c, d = box
    if a > c:
        a, c = c, a
    if b > d:
        b, d = d, b
    y_span = c - a
    x_span = d - b
    if y_span > x_span * 1.05:
        return [b, a, d, c]
    return [a, b, c, d]


def _normalize_detection(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    if "box_2d" in out and isinstance(out["box_2d"], list):
        out["box_2d"] = normalize_box_2d([float(x) for x in out["box_2d"]])
    return out


async def analyze_image_base64(image_base64: str, *, zone: str, agent_id: str) -> list[dict[str, Any]]:
    
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "YOLO model not loaded and OPENROUTER_API_KEY is not set. "
            "Place weights at weights/best.pt or configure OpenRouter."
        )

    image_data_uri = f"data:image/jpeg;base64,{image_base64}"
    user_prompt = (
        f"Zone: {zone}\nAgent: {agent_id}\n\n"
        f"{_scenario_text()}\n"
        f"{_detection_schema_hint()}"
    )

    headers: dict[str, str] = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_http_referer:
        headers["HTTP-Referer"] = settings.openrouter_http_referer
    if settings.openrouter_x_title:
        headers["X-Title"] = settings.openrouter_x_title

    payload: dict[str, Any] = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                ],
            },
        ],
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(base_url=settings.openrouter_base_url, timeout=60) as client:
        resp = await client.post("/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join([str(x) for x in content])

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("[")
        end = content.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(content[start : end + 1])

    if isinstance(parsed, dict) and "detections" in parsed:
        parsed = parsed["detections"]

    if not isinstance(parsed, list):
        raise ValueError("Model output is not a JSON array")

    cleaned: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            cleaned.append(_normalize_detection(item))
    return cleaned
