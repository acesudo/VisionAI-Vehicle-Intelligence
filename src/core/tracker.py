"""
Vehicle Tracker Module (Deep SORT)
====================================
Provides consistent vehicle IDs across video frames
using Deep SORT tracking algorithm.
"""

import numpy as np
import logging
from typing import List, Dict, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MAX_AGE, N_INIT, MAX_COSINE_DISTANCE

logger = logging.getLogger(__name__)


class VehicleTracker:
    """
    Wraps Deep SORT for consistent vehicle tracking across frames.
    Each tracked vehicle receives a unique, persistent vehicle_id.
    """

    def __init__(self, max_age=None, n_init=None, max_cosine_dist=None):
        self.max_age = max_age or MAX_AGE
        self.n_init = n_init or N_INIT
        self.max_cosine_dist = max_cosine_dist or MAX_COSINE_DISTANCE
        self._tracker = None
        self._initialized = False
        self._orphan_counter = 5000

    def _init_tracker(self):
        """Initialize the Deep SORT tracker."""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort

            self._tracker = DeepSort(
                max_age=self.max_age,
                n_init=self.n_init,
                max_cosine_distance=self.max_cosine_dist,
                nn_budget=100,
                embedder="mobilenet",
                half=True,
                embedder_gpu=True
            )
            self._initialized = True
            logger.info("Deep SORT tracker initialized")
        except ImportError:
            logger.warning(
                "deep-sort-realtime not installed. "
                "Using simple ID assignment fallback."
            )
            self._initialized = False
        except Exception as e:
            logger.warning(f"Failed to init Deep SORT: {e}. Using fallback.")
            self._initialized = False

    @property
    def tracker(self):
        if self._tracker is None:
            self._init_tracker()
        return self._tracker

    @property
    def next_id(self):
        """Get the next safe ID for an orphan vehicle."""
        self._orphan_counter += 1
        return self._orphan_counter

    def update(self, detections: List[Dict],
               frame: np.ndarray) -> List[Dict]:
        """
        Update tracker with new detections and return tracked objects
        with consistent vehicle_ids.

        Args:
            detections: List of dicts with 'bbox' [x1,y1,x2,y2] and 'confidence'
            frame: Current video frame (BGR)

        Returns:
            List of tracked detections with 'vehicle_id' assigned
        """
        if not detections:
            return []

        if not self._initialized:
            self._init_tracker()

        if self._initialized and self._tracker is not None:
            return self._update_deepsort(detections, frame)
        else:
            return self._update_fallback(detections)

    def _update_deepsort(self, detections: List[Dict],
                         frame: np.ndarray) -> List[Dict]:
        """Update using Deep SORT."""
        # Convert detections to Deep SORT format: [[x1, y1, w, h], conf, class]
        raw_detections = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w, h = x2 - x1, y2 - y1
            raw_detections.append(
                ([x1, y1, w, h], det["confidence"], det.get("vehicle_type", "car"))
            )

        # Update tracker
        tracks = self.tracker.update_tracks(raw_detections, frame=frame)

        tracked = []
        for track in tracks:
            if not track.is_confirmed() and track.time_since_update > 1:
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()  # [left, top, right, bottom]
            bbox = [int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])]

            # Match back to original detection for metadata
            best_match = self._match_detection(bbox, detections)

            tracked.append({
                "vehicle_id": int(track_id),
                "bbox": bbox,
                "confidence": best_match.get("confidence", 0.0),
                "vehicle_type": best_match.get("vehicle_type", "car")
            })

        return tracked

    def _update_fallback(self, detections: List[Dict]) -> List[Dict]:
        """Simple fallback: assign sequential IDs (no cross-frame tracking)."""
        if not hasattr(self, '_next_id'):
            self._next_id = 1

        tracked = []
        for det in detections:
            tracked.append({
                "vehicle_id": self._next_id,
                "bbox": det["bbox"],
                "confidence": det.get("confidence", 0.0),
                "vehicle_type": det.get("vehicle_type", "car")
            })
            self._next_id += 1

        return tracked

    def _match_detection(self, track_bbox: List[int],
                         detections: List[Dict]) -> Dict:
        """
        Match a track bbox to the nearest original detection
        using IoU (Intersection over Union).
        """
        best_iou = 0.0
        best_det = detections[0] if detections else {}

        for det in detections:
            iou = self._compute_iou(track_bbox, det["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_det = det

        return best_det

    @staticmethod
    def _compute_iou(box1: List[int], box2: List[int]) -> float:
        """Compute IoU between two [x1,y1,x2,y2] bounding boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / max(union, 1e-6)

    def reset(self):
        """Reset the tracker state."""
        self._tracker = None
        self._initialized = False
        if hasattr(self, '_next_id'):
            self._next_id = 1
        logger.info("Tracker reset")
