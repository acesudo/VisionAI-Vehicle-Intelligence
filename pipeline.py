"""
Main Inference Pipeline
========================
Orchestrates: Image → Preprocess → Detect → OCR → Stabilize → Store
"""
import cv2
import numpy as np
import logging
import time
from datetime import datetime
from typing import List, Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import RESULTS_DIR
from src.core.detector import VehicleDetector
from src.core.ocr import PlateOCR
from src.core.tracker import VehicleTracker
from src.utils.preprocessor import ImagePreprocessor
from src.utils.stabilizer import PlateStabilizer

logger = logging.getLogger(__name__)


class VehicleIntelligencePipeline:
    def __init__(self, use_db=True, db_type="sqlite"):
        self.use_db = use_db
        self.db_type = db_type
        self.detector = VehicleDetector()
        self.ocr = PlateOCR()
        self.tracker = VehicleTracker()
        self.stabilizer = PlateStabilizer()
        self.preprocessor = ImagePreprocessor()
        self.db = None
        self._metrics = {
            "total_vehicles": 0, "total_plates": 0,
            "total_ocr_ok": 0, "inf_times": [],
            "current_vehicles": 0, "current_plates": 0
        }

    def initialize(self):
        self.detector.load_models()
        if self.use_db:
            if self.db_type == "mongodb":
                from src.database.mongodb import VehicleDatabase
            elif self.db_type == "mysql":
                from src.database.mysql_db import VehicleDatabase
            else:
                from src.database.sqlite_db import VehicleDatabase
            self.db = VehicleDatabase()
            self.db.connect()
        logger.info("Pipeline initialized")

    def reset_state(self):
        """Reset tracker and stabilizer state for independent images."""
        self.tracker = VehicleTracker()
        self.stabilizer = PlateStabilizer()

    def process_image(self, image, image_name="unknown.jpg", source="dataset"):
        t0 = time.time()
        self._metrics["current_vehicles"] = 0
        self._metrics["current_plates"] = 0
        
        quality = self.preprocessor.detect_quality(image)
        pre = self.preprocessor.preprocess(image)
        h, w = pre.shape[:2]

        # 1. Global Detection
        vehs = self.detector.detect_vehicles(image)
        global_plates = self.detector.detect_plates(pre) # Detect on full image for robustness
        
        # 2. Association & Tracking
        # First, update tracker with vehicles
        tracked_vehs = self.tracker.update(vehs, pre)
        
        results = []
        assigned_plates = set()

        # 3. Associate plates to tracked vehicles
        for v in tracked_vehs:
            vid = v["vehicle_id"]; vbox = v["bbox"]
            vtype = v.get("vehicle_type", "car"); vconf = v.get("confidence", 0.0)
            self._metrics["total_vehicles"] += 1
            self._metrics["current_vehicles"] += 1

            # Find best matching plate for this vehicle
            best_plate = None
            best_iou = 0.0
            best_plate_idx = -1
            
            for i, p in enumerate(global_plates):
                if i in assigned_plates: continue
                pbox = p["bbox"]
                # Calculate overlap
                iou = self._calculate_iou(vbox, pbox)
                # Or check if plate center is inside vehicle box
                p_center = [(pbox[0]+pbox[2])/2, (pbox[1]+pbox[3])/2]
                is_inside = (vbox[0] <= p_center[0] <= vbox[2] and 
                             vbox[1] <= p_center[1] <= vbox[3])
                
                if (iou > best_iou or is_inside) and (iou > 0.0 or is_inside):
                    best_plate = p
                    best_plate_idx = i
                    if is_inside: iou += 0.5 # Boost if inside
                    best_iou = iou
            
            pdet = False; ptxt = "UNKNOWN"; pconf = 0.0; pbox_abs = None
            
            if best_plate:
                assigned_plates.add(best_plate_idx)
                pdet = True
                pbox_abs = best_plate["bbox"]
                self._metrics["total_plates"] += 1
                self._metrics["current_plates"] += 1
                
                # Crop and OCR
                plate_crop = self.detector.crop_region(pre, pbox_abs, padding=0.15)
                ptxt, pconf = self.ocr.read_plate(plate_crop) if plate_crop.size > 0 else ("UNKNOWN", 0.0)
                
                if ptxt and ptxt != "UNKNOWN":
                    self._metrics["total_ocr_ok"] += 1
                    self.stabilizer.add_reading(vid, ptxt, pconf)

            results.append(self._build(vid, vtype, vbox, vconf, pdet, ptxt, pconf, pbox_abs, image_name, source))

        # 4. Handle Orphaned Plates (Plates with no vehicle detected)
        for i, p in enumerate(global_plates):
            if i in assigned_plates: continue
            # Infer vehicle from this orphan plate
            pbox = p["bbox"]
            vbox = self.detector.infer_vehicle_from_plate(pbox, w, h)
            
            # Create a virtual vehicle for this plate
            vid = self.tracker.next_id
            
            self._metrics["total_vehicles"] += 1
            self._metrics["current_vehicles"] += 1
            self._metrics["total_plates"] += 1
            self._metrics["current_plates"] += 1
            
            plate_crop = self.detector.crop_region(pre, pbox, padding=0.15)
            ptxt, pconf = self.ocr.read_plate(plate_crop) if plate_crop.size > 0 else ("UNKNOWN", 0.0)
            
            if ptxt and ptxt != "UNKNOWN":
                self._metrics["total_ocr_ok"] += 1
                self.stabilizer.add_reading(vid, ptxt, pconf)
                
            results.append(self._build(vid, "car", vbox, p["confidence"], True, ptxt, pconf, pbox, image_name, source))

        if self.db and results:
            self.db.insert_many_detections(results)
        self._metrics["inf_times"].append(round((time.time()-t0)*1000,2))
        
        return {
            "detections": results,
            "quality": quality,
            "metrics": self.get_metrics()
        }

    def _calculate_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        return interArea / float(boxAArea + boxBArea - interArea)

    def process_video(self, video_path, source="real_time", max_frames=None, frame_skip=1):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        all_r = []; fc = 0; pc = 0; vname = os.path.basename(video_path)
        while True:
            ret, frame = cap.read()
            if not ret: break
            fc += 1
            if fc % frame_skip != 0: continue
            if max_frames and pc >= max_frames: break
            r = self.process_image(frame, f"{vname}_frame_{fc:06d}.jpg", source)
            all_r.extend(r); pc += 1
        cap.release()
        return all_r

    def process_image_file(self, path, source="dataset"):
        img = cv2.imread(path)
        if img is None: return []
        return self.process_image(img, os.path.basename(path), source)

    def _build(self, vid, vtype, vbox, conf, pdet, ptxt, pconf, pbox, iname, src):
        return {
            "vehicle_id": vid, "vehicle_type": vtype,
            "plate_detected": pdet, "plate_text": ptxt,
            "ocr_confidence": f"{round(pconf * 100, 2)}%" if pconf else "0%",
            "final_plate": self.stabilizer.get_final_plate(vid),
            "plate_candidates": self.stabilizer.get_candidates(vid),
            "confidence": round(conf,4), "vehicle_bbox": vbox,
            "plate_bbox": pbox,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": src, "image_name": iname
        }

    def get_metrics(self):
        tv = self._metrics["total_vehicles"]; it = self._metrics["inf_times"]
        return {
            "total_vehicles": tv,
            "current_vehicles": self._metrics["current_vehicles"],
            "plates_detected": self._metrics["total_plates"],
            "current_plates": self._metrics["current_plates"],
            "ocr_success": self._metrics["total_ocr_ok"],
            "plate_rate": round(self._metrics["total_plates"]/max(tv,1),4),
            "ocr_accuracy": round(self._metrics["total_ocr_ok"]/max(self._metrics["total_plates"],1),4),
            "avg_inference_ms": round(sum(it)/max(len(it),1),2),
            "frames_processed": len(it)
        }

    def draw_results(self, image, results):
        out = image.copy()
        for d in results:
            x1,y1,x2,y2 = d["vehicle_bbox"]
            c = (0,255,0) if d["plate_detected"] else (0,0,255)
            cv2.rectangle(out,(x1,y1),(x2,y2),c,2)
            
            v_lbl = f"ID:{d['vehicle_id']} {d['vehicle_type']}"
            cv2.putText(out,v_lbl,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,c,2)
            
            if d["plate_bbox"]:
                px1,py1,px2,py2 = d["plate_bbox"]
                # Bolder Cyan box for plate
                cv2.rectangle(out,(px1,py1),(px2,py2),(255,255,0),3)
                
                # Plate Text Label
                p_text = d["plate_text"]
                if p_text and p_text != "UNKNOWN":
                    # Draw background for text
                    (tw, th), _ = cv2.getTextSize(p_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(out, (px1, py1-th-10), (px1+tw, py1), (255,255,0), -1)
                    cv2.putText(out, p_text, (px1, py1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
        return out


if __name__ == "__main__":
    import argparse, json
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("input"); p.add_argument("--no-db",action="store_true")
    a = p.parse_args()
    pipe = VehicleIntelligencePipeline(use_db=not a.no_db)
    pipe.initialize()
    ext = os.path.splitext(a.input)[1].lower()
    if ext in [".mp4",".avi",".mov",".mkv"]:
        r = pipe.process_video(a.input)
    else:
        r = pipe.process_image_file(a.input)
    print(json.dumps(r, indent=2))
    print(json.dumps(pipe.get_metrics(), indent=2))
