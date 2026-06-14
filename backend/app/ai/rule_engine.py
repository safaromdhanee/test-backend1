from __future__ import annotations

from typing import Any

NON_CONFORMITY_CLASSES = {
    "open",
    "semi",
    "chemical",
    "Spill",
    "die",
    "fire",
    "hurt",
    "warning",
    "cross",
    "chair",
    "box",
    "blocked_exit_corridor",
}

SEVERITY_MAP = {
    "open": "critical",
    "semi": "high",
    "chemical": "high",
    "Spill": "critical",
    "die": "high",
    "fire": "high",
    "hurt": "high",
    "warning": "medium",
    "cross": "medium",
    "chair": "critical",
    "box": "critical",
    "blocked_exit_corridor": "critical",
}

INSTRUCTION_MAP = {
    "open": "Fermer et verrouiller immédiatement. Vérifier le badge d'accès.",
    "semi": "Fermer complètement la porte. Vérifier le verrouillage.",
    "chemical": "Identifier le produit. Vérifier la conformité du stockage.",
    "Spill": "URGENT — Contenir le déversement. Alerter le responsable laboratoire.",
    "die": "Identifier le produit. Vérifier la conformité du stockage.",
    "fire": "Identifier le produit. Vérifier la conformité du stockage.",
    "hurt": "Identifier le produit. Vérifier la conformité du stockage.",
    "warning": "Vérifier la signalétique et la conformité de la zone.",
    "cross": "Vérifier la signalétique et la conformité de la zone.",
    "chair": "Dégager le couloir d'évacuation immédiatement.",
    "box": "Déplacer l'obstacle. Le couloir doit rester libre en permanence.",
    "blocked_exit_corridor": "Dégager le couloir d'évacuation immédiatement.",
}

CONFORMING_LABELS = {
    "closed",
    "safety",
    "traffic",
}


def evaluate(detections: list[dict[str, Any]], zone_id: str) -> list[dict[str, Any]]:
    """
    Apply business rules to raw detections.
    Returns only true non-conformities (anomalies).
    """
    del zone_id
    labels_present = {d["label"] for d in detections}
    evacuation_context = labels_present & {"door", "staircase", "fire extinguisher", "safety", "traffic"}
    anomalies: list[dict[str, Any]] = []

    for det in detections:
        label = det["label"]

        if label in CONFORMING_LABELS:
            continue

        if label in ("chair", "box") and not evacuation_context:
            continue

        if label not in NON_CONFORMITY_CLASSES:
            continue

        anomalies.append(
            {
                "label": label,
                "status": det.get("status", "detected"),
                "box_2d": det["box_2d"],
                "confidence": det.get("confidence"),
                "scenario": det.get("scenario"),
                "message": det.get("message", ""),
                "severity": SEVERITY_MAP.get(label, "medium"),
                "instruction": INSTRUCTION_MAP.get(label, ""),
            }
        )

    return anomalies
