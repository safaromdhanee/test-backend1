from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_inspection_pdf(inspection: dict[str, Any]) -> bytes:
    """Generate a PDF report for one inspection document from MongoDB."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=2 * cm, leftMargin=2 * cm)
    styles = getSampleStyleSheet()
    story: list[Any] = []

    insp_id = str(inspection.get("_id", ""))
    zone = inspection.get("zone", "—")
    agent_id = inspection.get("agent_id", "—")
    status = inspection.get("status", "pending")
    ts = inspection.get("timestamp")
    if isinstance(ts, datetime):
        ts_str = ts.strftime("%Y-%m-%d %H:%M UTC")
    else:
        ts_str = str(ts) if ts else "—"

    story.append(Paragraph("Rapport d'inspection AR", styles["Title"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(f"<b>Inspection ID:</b> {insp_id}", styles["Normal"]))
    story.append(Paragraph(f"<b>Zone:</b> {zone}", styles["Normal"]))
    story.append(Paragraph(f"<b>Agent:</b> {agent_id}", styles["Normal"]))
    story.append(Paragraph(f"<b>Statut:</b> {status}", styles["Normal"]))
    story.append(Paragraph(f"<b>Date:</b> {ts_str}", styles["Normal"]))
    story.append(Spacer(1, 0.8 * cm))

    detections = inspection.get("detections") or []
    story.append(Paragraph(f"<b>Anomalies détectées ({len(detections)})</b>", styles["Heading2"]))
    story.append(Spacer(1, 0.3 * cm))

    if not detections:
        story.append(Paragraph("Aucune anomalie enregistrée.", styles["Normal"]))
    else:
        table_data = [["Label", "Statut", "Scénario", "Confiance", "Message"]]
        for d in detections:
            table_data.append(
                [
                    d.get("label", ""),
                    d.get("status", ""),
                    d.get("scenario", ""),
                    f"{d.get('confidence', '')}",
                    (d.get("message") or "")[:80],
                ]
            )
        table = Table(table_data, colWidths=[3.2 * cm, 2.2 * cm, 2 * cm, 2.2 * cm, 6 * cm])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4f8")]),
                ]
            )
        )
        story.append(table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
