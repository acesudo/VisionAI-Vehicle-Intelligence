"""
MySQL Integration Module
===========================
Handles storing detection results in MySQL using the JSON data type.
"""

import mysql.connector
from mysql.connector import errorcode
import json
from datetime import datetime
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DB

logger = logging.getLogger(__name__)

class VehicleDatabase:
    """MySQL interface for vehicle detection results."""

    def __init__(self, host=None, user=None, password=None, db_name=None):
        self.host = host or MYSQL_HOST
        self.user = user or MYSQL_USER
        self.password = password or MYSQL_PASSWORD
        self.db_name = db_name or MYSQL_DB
        self.conn = None
        self.cursor = None

    def connect(self):
        """Establish connection to MySQL and create table if not exists."""
        try:
            self.conn = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                autocommit=True  # Ensure every insert is saved immediately
            )
            self.cursor = self.conn.cursor()

            # Create DB if not exists
            self.cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.db_name}")
            self.conn.database = self.db_name

            # Create table with JSON column
            create_table_query = """
            CREATE TABLE IF NOT EXISTS detections (
                id INT AUTO_INCREMENT PRIMARY KEY,
                vehicle_id INT,
                plate_text VARCHAR(50),
                timestamp DATETIME,
                image_name VARCHAR(255),
                raw_json JSON
            )
            """
            self.cursor.execute(create_table_query)
            self.conn.commit()
            logger.info(f"Connected to MySQL: {self.db_name}")
            return True
        except mysql.connector.Error as err:
            logger.error(f"MySQL connection failed: {err}")
            return False

    def insert_detection(self, detection: dict):
        """Insert a detection record with its raw JSON."""
        try:
            if not self.conn or not self.conn.is_connected():
                self.connect()

            query = """
            INSERT INTO detections (vehicle_id, plate_text, timestamp, image_name, raw_json)
            VALUES (%s, %s, %s, %s, %s)
            """
            
            # Prepare data
            vid = detection.get("vehicle_id")
            plate = detection.get("plate_text", "UNKNOWN")
            ts_str = detection.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            img = detection.get("image_name", "upload_feed.jpg")
            raw_json = json.dumps(detection)

            self.cursor.execute(query, (vid, plate, ts, img, raw_json))
            self.conn.commit() # Force save
            logger.info(f"Record saved to MySQL: Vehicle {vid}")
            return True
        except Exception as e:
            logger.error(f"Failed to insert to MySQL: {e}")
            return False

    def insert_many_detections(self, detections: list):
        success = 0
        for det in detections:
            if self.insert_detection(det):
                success += 1
        return success

    def get_all_detections(self, limit=100):
        try:
            self.cursor.execute(f"SELECT raw_json FROM detections ORDER BY timestamp DESC LIMIT {limit}")
            rows = self.cursor.fetchall()
            return [json.loads(row[0]) for row in rows]
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return []

    def get_stats(self):
        try:
            self.cursor.execute("SELECT COUNT(*) FROM detections")
            total = self.cursor.fetchone()[0]
            self.cursor.execute("SELECT COUNT(*) FROM detections WHERE plate_text IS NOT NULL AND plate_text != 'UNKNOWN'")
            with_plates = self.cursor.fetchone()[0]
            return {
                "total_detections": total,
                "plates_detected": with_plates,
                "plates_missing": total - with_plates
            }
        except:
            return {}

    def close(self):
        if self.conn:
            self.conn.close()
