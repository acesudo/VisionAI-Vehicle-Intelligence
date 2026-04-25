"""
Plate Stabilization Module
===========================
Maintains plate text history per vehicle and uses hybrid
confidence-based scoring + majority voting to produce stable
final_plate assignments that don't flicker across frames.
"""

from collections import defaultdict, Counter
from typing import Optional, Dict, List, Tuple
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import PLATE_HISTORY_SIZE, STABILITY_THRESHOLD


class PlateStabilizer:
    """
    Maintains OCR history per tracked vehicle and applies
    stabilization to prevent random plate text changes.
    """

    def __init__(self, history_size=None, stability_threshold=None):
        self.history_size = history_size or PLATE_HISTORY_SIZE
        self.stability_threshold = stability_threshold or STABILITY_THRESHOLD

        # vehicle_id -> list of {"text": str, "confidence": float}
        self._history: Dict[int, List[Dict]] = defaultdict(list)
        # vehicle_id -> current final_plate
        self._final_plates: Dict[int, Optional[str]] = {}

    def add_reading(self, vehicle_id: int, plate_text: Optional[str],
                    confidence: float = 0.0):
        """Add a new OCR reading for a tracked vehicle."""
        if plate_text is None or plate_text == "UNKNOWN":
            return

        history = self._history[vehicle_id]
        history.append({
            "text": plate_text.strip().upper(),
            "confidence": confidence
        })

        # Keep only the most recent readings
        if len(history) > self.history_size:
            self._history[vehicle_id] = history[-self.history_size:]

        # Recompute final plate
        self._update_final_plate(vehicle_id)

    def _update_final_plate(self, vehicle_id: int):
        """
        Hybrid stabilization:
        1. Count occurrences of each plate text (majority voting)
        2. Weight by OCR confidence (confidence scoring)
        3. Pick the plate with highest weighted score
        """
        history = self._history[vehicle_id]
        if not history:
            return

        # Weighted scoring: count * avg_confidence
        text_scores: Dict[str, float] = defaultdict(float)
        text_counts: Dict[str, int] = defaultdict(int)
        text_confidences: Dict[str, List[float]] = defaultdict(list)

        for entry in history:
            text = entry["text"]
            conf = entry["confidence"]
            text_counts[text] += 1
            text_confidences[text].append(conf)

        for text, count in text_counts.items():
            avg_conf = sum(text_confidences[text]) / len(text_confidences[text])
            # Hybrid score: count acts as voting, multiplied by avg confidence
            text_scores[text] = count * avg_conf

        # Select the plate with highest hybrid score
        best_plate = max(text_scores, key=text_scores.get)
        best_count = text_counts[best_plate]

        # Only assign as final if it meets stability threshold
        # or if it's the only candidate
        if best_count >= self.stability_threshold or len(text_scores) == 1:
            self._final_plates[vehicle_id] = best_plate
        elif vehicle_id not in self._final_plates:
            # Assign tentatively if no final plate yet
            self._final_plates[vehicle_id] = best_plate

    def get_final_plate(self, vehicle_id: int) -> Optional[str]:
        """Get the stabilized final plate for a vehicle."""
        return self._final_plates.get(vehicle_id)

    def get_candidates(self, vehicle_id: int) -> List[Dict]:
        """Get all plate candidates with their confidences for a vehicle."""
        history = self._history.get(vehicle_id, [])
        if not history:
            return []

        # Aggregate unique texts with their best confidence
        candidates = {}
        for entry in history:
            text = entry["text"]
            conf = entry["confidence"]
            if text not in candidates or conf > candidates[text]:
                candidates[text] = conf

        return [
            {"text": text, "confidence": round(conf, 4)}
            for text, conf in sorted(
                candidates.items(), key=lambda x: x[1], reverse=True
            )
        ]

    def clear_vehicle(self, vehicle_id: int):
        """Remove all history for a vehicle (e.g., when track is lost)."""
        self._history.pop(vehicle_id, None)
        self._final_plates.pop(vehicle_id, None)

    def get_stats(self) -> Dict:
        """Return statistics about tracked vehicles."""
        return {
            "tracked_vehicles": len(self._history),
            "finalized_plates": len(self._final_plates),
            "total_readings": sum(len(h) for h in self._history.values())
        }
