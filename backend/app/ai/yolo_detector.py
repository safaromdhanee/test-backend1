from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from app.core.config import settings


class YOLODetector:
    

    _instance: YOLODetector | None = None
    _lock = threading.Lock()

    def __new__(cls) -> YOLODetector:
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self, model_path: str, confidence: float | None = None) -> None:
        if self._initialized:
            return
        from ultralytics.models.yolo import YOLO

        self.model = YOLO(model_path)
        self.confidence = confidence if confidence is not None else settings.yolo_confidence
        self.class_names: dict[int, str] = self.model.names
        self._initialized = True
        print(f"[YOLODetector] Loaded model: {model_path}")
        print(f"[YOLODetector] Classes: {list(self.class_names.values())}")

    def detect(self, img_bytes: bytes) -> list[dict[str, Any]]:
        """
        Run inference on raw image bytes.
        box_2d is in 640px space for Unity CoordinateConverter (yoloImgSize=640).
        """
        if not self._initialized:
            raise RuntimeError("YOLODetector not initialized — call initialize() at startup")

        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")

        h, w = img.shape[:2]
        results = self.model.predict(
            img,
            conf=self.confidence,
            verbose=False,
            imgsz=settings.yolo_img_size,
        )[0]

        detections: list[dict[str, Any]] = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = self.class_names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            scale_x = settings.yolo_img_size / w
            scale_y = settings.yolo_img_size / h

            detections.append(
                {
                    "label": label,
                    "status": self._label_to_status(label),
                    "box_2d": [
                        x1 * scale_x,
                        y1 * scale_y,
                        x2 * scale_x,
                        y2 * scale_y,
                    ],
                    "confidence": conf,
                    "scenario": self._label_to_scenario(label),
                    "message": self._label_to_message(label),
                }
            )
        return detections

    @staticmethod
    def _label_to_status(label: str) -> str:
        if label == "open":
            return "open"
        if label == "closed":
            return "closed"
        if label == "semi":
            return "semi"
        if label in ("chair", "box"):
            return "blocking"
        if label in ("chemical", "Spill"):
            return "spill"
        if label in ("die", "fire", "hurt", "safety", "traffic", "warning", "cross"):
            return "detected"
        return "detected"

    @staticmethod
    def _label_to_scenario(label: str) -> str | None:
        doors = {"open", "closed", "semi", "door", "window"}
        lab_equipment = {
            "Beaker", "Buchner_Funnel", "Conical_Flask", "Funnel", "Glass_Rod",
            "Measuring_Cylinder", "Mechanical_Balance_Scale", "Pear shaped flask",
            "Pipette", "Porcelain_Mortar Pestle", "Reagent_Bottle", "Round_Bottom_Flask",
            "Separating_Funnel", "Spirit_Lamp", "TestTube_Holder", "Test_Tube",
            "Volumetric_Flask", "Wash_Bottle", "Weighing_Bottle",
        }
        spills = {"chemical", "Spill"}
        warnings = {"safety", "traffic", "warning", "T_rotated_90_deg", "cross", "die", "fire", "hurt"}
        evacuation = {"chair", "box", "fire extinguisher", "staircase", "person"}
        if label in doors:
            return "1"
        if label in lab_equipment:
            return "2"
        if label in spills or label in warnings:
            return "3"
        if label in evacuation:
            return "4"
        return None

    @staticmethod
    def _label_to_message(label: str) -> str:
        messages = {
            "open": "Porte laissée ouverte",
            "closed": "Porte fermée — conforme",
            "semi": "Porte partiellement ouverte",
            "chemical": "Produit chimique détecté",
            "Spill": "Déversement chimique détecté",
            "die": "Pictogramme danger mort — détecté",
            "fire": "Pictogramme danger incendie — détecté",
            "hurt": "Pictogramme danger blessure — détecté",
            "safety": "Signalétique de sécurité détectée",
            "warning": "Panneau d'avertissement détecté",
            "chair": "Chaise dans couloir d'évacuation",
            "box": "Boîte obstruant le passage",
            "door": "Porte détectée",
            "window": "Fenêtre détectée",
        }
        return messages.get(label, label.replace("_", " "))


detector = YOLODetector()
