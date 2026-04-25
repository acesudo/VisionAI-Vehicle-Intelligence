"""
Vehicle & License Plate Detector Module
=========================================
Uses YOLOv8 for both vehicle detection (pretrained COCO)
and license plate detection (fine-tuned custom model).
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    VEHICLE_MODEL_PATH, PLATE_MODEL_PATH,
    CONFIDENCE_THRESHOLD, PLATE_CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD, VEHICLE_CLASSES
)

logger = logging.getLogger(__name__)


class VehicleDetector:
    """
    Dual-model detector:
    - Model 1: YOLOv8n pretrained on COCO for vehicle detection
    - Model 2: YOLOv8n fine-tuned for license plate detection
    """

    def __init__(self, vehicle_model_path=None, plate_model_path=None):
        self.vehicle_model_path = vehicle_model_path or VEHICLE_MODEL_PATH
        self.plate_model_path = plate_model_path or PLATE_MODEL_PATH
        self.vehicle_model = None
        self.plate_model = None
        self._vehicle_classes = VEHICLE_CLASSES

    def load_models(self):
        """Load both YOLO models."""
        logger.info("Loading vehicle detection model...")
        try:
            self.vehicle_model = YOLO(self.vehicle_model_path)
            logger.info(f"Vehicle model loaded: {self.vehicle_model_path}")
        except Exception as e:
            logger.error(f"Failed to load vehicle model: {e}")
            # Fall back to downloading pretrained model
            logger.info("Downloading YOLOv8n pretrained model...")
            self.vehicle_model = YOLO("yolov8n.pt")

        logger.info("Loading plate detection model...")
        try:
            if os.path.exists(self.plate_model_path):
                self.plate_model = YOLO(self.plate_model_path)
                logger.info(f"Plate model loaded: {self.plate_model_path}")
            else:
                logger.warning(
                    f"Plate model not found at {self.plate_model_path}. "
                    "Using vehicle model for plate region estimation."
                )
                self.plate_model = None
        except Exception as e:
            logger.warning(f"Failed to load plate model: {e}")
            self.plate_model = None

    def detect_vehicles(self, image: np.ndarray,
                        conf_thresh: float = None) -> List[Dict]:
        """
        Detect vehicles in an image.
        Returns list of detections with bounding boxes, class, and confidence.
        """
        if self.vehicle_model is None:
            self.load_models()

        conf = conf_thresh or CONFIDENCE_THRESHOLD

        results = self.vehicle_model(
            image, conf=conf, iou=IOU_THRESHOLD, verbose=False
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                # Filter only vehicle classes from COCO
                if cls_id not in self._vehicle_classes:
                    continue

                bbox = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                confidence = float(boxes.conf[i].item())
                vehicle_type = self._vehicle_classes[cls_id]

                detections.append({
                    "bbox": bbox,  # [x1, y1, x2, y2]
                    "confidence": round(confidence, 4),
                    "vehicle_type": vehicle_type,
                    "class_id": cls_id
                })

        return detections

    def detect_plates(self, vehicle_crop: np.ndarray,
                      conf_thresh: float = None) -> List[Dict]:
        """
        Detect license plates within a cropped vehicle image.
        Falls back to heuristic region estimation if YOLO plate model fails or is missing.
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return []

        conf = conf_thresh or PLATE_CONFIDENCE_THRESHOLD

        plates = []
        if self.plate_model is not None:
            plates = self._detect_plates_yolo(vehicle_crop, conf)
            
        if not plates:
            plates = self._detect_plates_heuristic(vehicle_crop)
            
        return plates

    def infer_vehicle_from_plate(self, plate_bbox: List[int], img_w: int, img_h: int) -> List[int]:
        """
        If a plate is found but no vehicle is detected, infer a vehicle box around the plate.
        Typically, a vehicle is ~5-10x the width of a plate and ~3-5x the height.
        """
        px1, py1, px2, py2 = plate_bbox
        pw = px2 - px1
        ph = py2 - py1
        
        # Approximate vehicle size relative to plate
        vx1 = max(0, px1 - pw * 2)
        vy1 = max(0, py1 - ph * 3)
        vx2 = min(img_w, px2 + pw * 2)
        vy2 = min(img_h, py2 + ph * 1.5) # Vehicles are mostly above the plate
        
        return [int(vx1), int(vy1), int(vx2), int(vy2)]

    def _detect_plates_yolo(self, crop: np.ndarray,
                            conf: float) -> List[Dict]:
        """Use the trained plate detection model."""
        results = self.plate_model(
            crop, conf=conf, iou=0.4, verbose=False
        )

        plates = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
                confidence = float(boxes.conf[i].item())
                plates.append({
                    "bbox": bbox,
                    "confidence": round(confidence, 4)
                })

        # Filter plates by aspect ratio (Plate is usually 2.5:1 to 5.5:1)
        valid_plates = []
        for p in plates:
            x1, y1, x2, y2 = p["bbox"]
            w, h = x2 - x1, y2 - y1
            if h == 0: continue
            aspect = w / h
            # Vietnamese motorcycle plates are often square-ish (aspect ~1.0)
            if 0.7 <= aspect <= 6.0:
                valid_plates.append(p)
        
        return valid_plates

    def _detect_plates_heuristic(self, crop: np.ndarray) -> List[Dict]:
        """
        Heuristic plate detection using contour analysis.
        Used as fallback when no trained plate model is available.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection
        edges = cv2.Canny(blur, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(
            edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        h_img, w_img = crop.shape[:2]
        plates = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / max(h, 1)

            # License plate aspect ratio is typically 2:1 to 5:1
            # and occupies a reasonable portion of the vehicle image
            if (2.0 <= aspect_ratio <= 6.0 and
                    w > w_img * 0.1 and
                    h > h_img * 0.02 and
                    w < w_img * 0.9 and
                    h < h_img * 0.5):

                area_ratio = (w * h) / (w_img * h_img)
                if 0.005 < area_ratio < 0.3:
                    plates.append({
                        "bbox": [x, y, x + w, y + h],
                        "confidence": round(0.3 + area_ratio, 4)
                    })

        # Return top candidate by confidence
        plates.sort(key=lambda p: p["confidence"], reverse=True)
        return plates[:1]  # Return at most 1 heuristic detection

    def crop_region(self, image: np.ndarray,
                    bbox: List[int], padding: float = 0.0) -> np.ndarray:
        """Crop a region from an image given [x1, y1, x2, y2] bbox with optional padding."""
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        if padding > 0:
            pw = (x2 - x1) * padding
            ph = (y2 - y1) * padding
            x1, y1 = x1 - pw, y1 - ph
            x2, y2 = x2 + pw, y2 + ph
            
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return np.array([])

        return image[int(y1):int(y2), int(x1):int(x2)].copy()

    def get_inference_time(self, image: np.ndarray) -> float:
        """Measure inference time in milliseconds."""
        start = time.time()
        self.detect_vehicles(image)
        return round((time.time() - start) * 1000, 2)
