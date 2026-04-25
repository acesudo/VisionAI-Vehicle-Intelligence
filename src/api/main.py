"""
FastAPI Backend
================
REST API for vehicle detection, training, and database queries.
"""
import os, sys, json, tempfile, shutil, logging
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import uvicorn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import UPLOAD_DIR, WEIGHTS_DIR
from pipeline import VehicleIntelligencePipeline
from src.database.mysql_db import VehicleDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vehicle Intelligence System API",
    description="AI-powered vehicle detection, plate recognition & tracking",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Global pipeline instance
pipeline = None
db = VehicleDatabase()


def get_pipeline():
    global pipeline
    if pipeline is None:
        pipeline = VehicleIntelligencePipeline(use_db=True, db_type="mysql")
        pipeline.initialize()
    return pipeline


@app.on_event("startup")
async def startup():
    db.connect()
    logger.info("API started")


@app.post("/detect")
async def detect(file: UploadFile = File(...),
                 source: str = Query("real_time")):
    """Accept image/video, run detection, return JSON, store in MongoDB."""
    try:
        pipe = get_pipeline()
        suffix = os.path.splitext(file.filename)[1].lower()
        tmp_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        import base64
        img_b64 = None
        if suffix in [".mp4", ".avi", ".mov", ".mkv", ".wmv"]:
            results = pipe.process_video(tmp_path, source=source)
            # Video results might need different handling, but for now we keep backward compatibility
            metrics = pipe.get_metrics()
            return JSONResponse({
                "status": "success",
                "detections": results,
                "count": len(results),
                "metrics": metrics
            })
        else:
            pipe.reset_state()
            img = cv2.imread(tmp_path)
            output = pipe.process_image(img, os.path.basename(tmp_path), source)
            results = output["detections"]
            quality = output["quality"]
            metrics = output["metrics"]
            
            annotated = pipe.draw_results(img, results)
            # Encode as base64
            _, buffer = cv2.imencode('.jpg', annotated)
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            return JSONResponse({
                "status": "success",
                "detections": results,
                "count": len(results),
                "metrics": metrics,
                "quality": quality,
                "image_base64": img_b64
            })
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(500, str(e))


@app.post("/train")
async def train(file: UploadFile = File(...),
                epochs: int = Query(50),
                classes: str = Query("license_plate")):
    """Upload dataset ZIP, train model, return metrics."""
    try:
        from training.train import train_from_zip
        tmp_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(tmp_path, "wb") as f:
            f.write(await file.read())
        class_list = [c.strip() for c in classes.split(",")]
        metrics = train_from_zip(tmp_path, class_list)
        return JSONResponse({"status": "success", "metrics": metrics})
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/detections")
async def get_detections(limit: int = Query(100),
                         plate: Optional[str] = Query(None)):
    """Query stored detections."""
    try:
        if plate:
            results = db.query_by_plate(plate)
        else:
            results = db.get_all_detections(limit)
        return JSONResponse({"status": "success", "data": results, "count": len(results)})
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/stats")
async def get_stats():
    """Get database and pipeline statistics."""
    try:
        db_stats = db.get_stats()
        pipe = get_pipeline()
        pipe_metrics = pipe.get_metrics()
        return JSONResponse({"db": db_stats, "pipeline": pipe_metrics})
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
