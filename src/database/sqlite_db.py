"""
SQLite Database Integration Module
====================================
Handles all database operations for storing and querying
vehicle detection results using a local SQLite file instead of MongoDB.
"""

import sqlite3
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import RESULTS_DIR

logger = logging.getLogger(__name__)

class VehicleDatabase:
    """SQLite interface for vehicle detection results."""

    def __init__(self, db_path=None):
        self.db_path = db_path or os.path.join(RESULTS_DIR, "vehicle_db.sqlite")
        self._conn = None
        
    def connect(self):
        """Establish connection to SQLite and set up tables/indexes."""
        try:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._create_tables()
            logger.info(f"Connected to SQLite DB: {self.db_path}")
            return True
        except Exception as e:
            logger.error(f"SQLite connection failed: {e}")
            return False
            
    def _create_tables(self):
        cursor = self._conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_id INTEGER,
                vehicle_type TEXT,
                plate_detected BOOLEAN,
                plate_text TEXT,
                final_plate TEXT,
                plate_candidates TEXT,
                confidence REAL,
                vehicle_bbox TEXT,
                plate_bbox TEXT,
                timestamp TEXT,
                source TEXT,
                image_name TEXT,
                UNIQUE(vehicle_id, image_name)
            )
        ''')
        # Create indexes for fast querying
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_plate_text ON detections(plate_text)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_vehicle_id ON detections(vehicle_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_image_name ON detections(image_name)')
        self._conn.commit()
        
    def close(self):
        """Close the SQLite connection."""
        if self._conn:
            self._conn.close()
            logger.info("SQLite connection closed")

    def _row_to_dict(self, row) -> Dict:
        """Helper to convert a SQLite Row to a Python dictionary."""
        d = dict(row)
        # Convert boolean
        d['plate_detected'] = bool(d['plate_detected'])
        # Parse JSON lists/dicts
        if d['plate_candidates']: d['plate_candidates'] = json.loads(d['plate_candidates'])
        if d['vehicle_bbox']: d['vehicle_bbox'] = json.loads(d['vehicle_bbox'])
        if d['plate_bbox']: d['plate_bbox'] = json.loads(d['plate_bbox'])
        return d
            
    def insert_detection(self, detection: Dict) -> bool:
        """
        Insert or update a detection record.
        Uses vehicle_id + image_name as the unique key.
        """
        if not self._conn: self.connect()
        try:
            cursor = self._conn.cursor()
            
            # Ensure required fields
            timestamp = detection.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            plate_detected = detection.get("plate_detected", False)
            plate_text = detection.get("plate_text")
            final_plate = detection.get("final_plate")
            
            # Serialize arrays to JSON
            plate_candidates = json.dumps(detection.get("plate_candidates", []))
            vehicle_bbox = json.dumps(detection.get("vehicle_bbox")) if detection.get("vehicle_bbox") else None
            plate_bbox = json.dumps(detection.get("plate_bbox")) if detection.get("plate_bbox") else None
            
            # Upsert: insert or replace based on UNIQUE constraint
            cursor.execute('''
                INSERT INTO detections (
                    vehicle_id, vehicle_type, plate_detected, plate_text, 
                    final_plate, plate_candidates, confidence, vehicle_bbox, 
                    plate_bbox, timestamp, source, image_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(vehicle_id, image_name) DO UPDATE SET
                    vehicle_type=excluded.vehicle_type,
                    plate_detected=excluded.plate_detected,
                    plate_text=excluded.plate_text,
                    final_plate=excluded.final_plate,
                    plate_candidates=excluded.plate_candidates,
                    confidence=excluded.confidence,
                    vehicle_bbox=excluded.vehicle_bbox,
                    plate_bbox=excluded.plate_bbox,
                    timestamp=excluded.timestamp,
                    source=excluded.source
            ''', (
                detection.get("vehicle_id"), detection.get("vehicle_type"),
                plate_detected, plate_text, final_plate, plate_candidates,
                detection.get("confidence"), vehicle_bbox, plate_bbox,
                timestamp, detection.get("source"), detection.get("image_name")
            ))
            self._conn.commit()
            return True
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

    def _query(self, sql: str, params: tuple = ()) -> List[Dict]:
        """Helper to execute SELECT queries and return a list of dictionaries."""
        if not self._conn: self.connect()
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    def query_by_plate(self, plate_text: str) -> List[Dict]:
        """Find all detections matching a plate text."""
        return self._query("SELECT * FROM detections WHERE plate_text = ?", (plate_text,))

    def query_by_time_range(self, start: str, end: str) -> List[Dict]:
        """Find detections within a time range."""
        return self._query("SELECT * FROM detections WHERE timestamp >= ? AND timestamp <= ?", (start, end))

    def query_by_image(self, image_name: str) -> List[Dict]:
        """Get all detections from a specific image."""
        return self._query("SELECT * FROM detections WHERE image_name = ?", (image_name,))

    def query_by_vehicle_id(self, vehicle_id: int) -> List[Dict]:
        """Get all detections for a specific tracked vehicle."""
        return self._query("SELECT * FROM detections WHERE vehicle_id = ?", (vehicle_id,))

    def get_all_detections(self, limit: int = 1000) -> List[Dict]:
        """Get all detections with an optional limit."""
        return self._query(f"SELECT * FROM detections ORDER BY timestamp DESC LIMIT {limit}")

    def get_stats(self) -> Dict:
        """Get database statistics."""
        if not self._conn: self.connect()
        cursor = self._conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM detections")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM detections WHERE plate_detected = 1")
        with_plates = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(DISTINCT final_plate) FROM detections WHERE final_plate IS NOT NULL")
        unique_plates = cursor.fetchone()[0]
        
        return {
            "total_detections": total,
            "plates_detected": with_plates,
            "plates_missing": total - with_plates,
            "unique_plates": unique_plates
        }

    def clear_all(self):
        """Delete all records (use with caution)."""
        if not self._conn: self.connect()
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM detections")
        deleted = cursor.rowcount
        self._conn.commit()
        logger.warning(f"Cleared {deleted} records from database")
        return deleted
