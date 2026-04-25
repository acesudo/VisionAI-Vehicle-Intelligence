"""
MongoDB Integration Module
============================
Handles all database operations for storing and querying
vehicle detection results.
"""

from pymongo import MongoClient, ASCENDING
from pymongo.errors import ConnectionFailure, DuplicateKeyError
from typing import Dict, List, Optional
from datetime import datetime
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MONGO_URI, MONGO_DB, MONGO_COLLECTION

logger = logging.getLogger(__name__)


class VehicleDatabase:
    """MongoDB interface for vehicle detection results."""

    def __init__(self, uri=None, db_name=None, collection_name=None):
        self.uri = uri or MONGO_URI
        self.db_name = db_name or MONGO_DB
        self.collection_name = collection_name or MONGO_COLLECTION
        self._client = None
        self._db = None
        self._collection = None

    def connect(self):
        """Establish connection to MongoDB and set up indexes."""
        try:
            self._client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
            # Force connection check
            self._client.admin.command("ping")
            self._db = self._client[self.db_name]
            self._collection = self._db[self.collection_name]

            # Create indexes for fast querying
            self._collection.create_index([("plate_text", ASCENDING)])
            self._collection.create_index([("timestamp", ASCENDING)])
            self._collection.create_index([("vehicle_id", ASCENDING)])
            self._collection.create_index([("image_name", ASCENDING)])

            logger.info(f"Connected to MongoDB: {self.db_name}.{self.collection_name}")
            return True
        except ConnectionFailure as e:
            logger.error(f"MongoDB connection failed: {e}")
            return False

    def close(self):
        """Close the MongoDB connection."""
        if self._client:
            self._client.close()
            logger.info("MongoDB connection closed")

    @property
    def collection(self):
        if self._collection is None:
            self.connect()
        return self._collection

    def insert_detection(self, detection: Dict) -> bool:
        """
        Insert or update a detection record.
        Uses vehicle_id + image_name as the unique key.
        """
        try:
            # Ensure required fields
            detection.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            detection.setdefault("plate_detected", False)
            detection.setdefault("plate_text", None)
            detection.setdefault("final_plate", None)
            detection.setdefault("plate_candidates", [])

            # Upsert: update if exists, insert if not
            filter_key = {
                "vehicle_id": detection.get("vehicle_id"),
                "image_name": detection.get("image_name")
            }

            result = self.collection.update_one(
                filter_key,
                {"$set": detection},
                upsert=True
            )

            return result.acknowledged
        except Exception as e:
            logger.error(f"Failed to insert detection: {e}")
            return False

    def insert_many_detections(self, detections: List[Dict]) -> int:
        """Insert multiple detection records. Returns count of successful inserts."""
        success_count = 0
        for det in detections:
            if self.insert_detection(det):
                success_count += 1
        return success_count

    def query_by_plate(self, plate_text: str) -> List[Dict]:
        """Find all detections matching a plate text."""
        results = list(self.collection.find(
            {"plate_text": plate_text},
            {"_id": 0}
        ))
        return results

    def query_by_time_range(self, start: str, end: str) -> List[Dict]:
        """Find detections within a time range."""
        results = list(self.collection.find(
            {"timestamp": {"$gte": start, "$lte": end}},
            {"_id": 0}
        ))
        return results

    def query_by_image(self, image_name: str) -> List[Dict]:
        """Get all detections from a specific image."""
        results = list(self.collection.find(
            {"image_name": image_name},
            {"_id": 0}
        ))
        return results

    def query_by_vehicle_id(self, vehicle_id: int) -> List[Dict]:
        """Get all detections for a specific tracked vehicle."""
        results = list(self.collection.find(
            {"vehicle_id": vehicle_id},
            {"_id": 0}
        ))
        return results

    def get_all_detections(self, limit: int = 1000) -> List[Dict]:
        """Get all detections with an optional limit."""
        results = list(self.collection.find(
            {}, {"_id": 0}
        ).sort("timestamp", -1).limit(limit))
        return results

    def get_stats(self) -> Dict:
        """Get database statistics."""
        total = self.collection.count_documents({})
        with_plates = self.collection.count_documents({"plate_detected": True})
        unique_plates = len(self.collection.distinct("final_plate"))

        return {
            "total_detections": total,
            "plates_detected": with_plates,
            "plates_missing": total - with_plates,
            "unique_plates": unique_plates
        }

    def clear_all(self):
        """Delete all records (use with caution)."""
        result = self.collection.delete_many({})
        logger.warning(f"Cleared {result.deleted_count} records from database")
        return result.deleted_count
