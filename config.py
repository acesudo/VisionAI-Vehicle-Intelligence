"""
Global configuration for Vehicle Intelligence System.
All paths, model settings, and database config are centralized here.
"""
import os

# ===================== PATHS =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
EXPORT_DIR = os.path.join(BASE_DIR, "exports")

# Ensure directories exist
for d in [WEIGHTS_DIR, DATASET_DIR, UPLOAD_DIR, RESULTS_DIR, EXPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# ===================== MODEL =====================
VEHICLE_MODEL_PATH = os.path.join(WEIGHTS_DIR, "yolov8n.pt")           # Pretrained COCO
PLATE_MODEL_PATH = os.path.join(WEIGHTS_DIR, "license_plate_v2.pt") # Latest robust model
CONFIDENCE_THRESHOLD = 0.15 # Lowered for better vehicle detection
PLATE_CONFIDENCE_THRESHOLD = 0.30 # Raised to avoid false plate regions
IOU_THRESHOLD = 0.45

# COCO vehicle class IDs
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# ===================== OCR =====================
OCR_LANGUAGES = ["en", "vi"]
OCR_GPU = True  # Set False if no GPU

# ===================== DATABASE =====================
# MongoDB (NoSQL)
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = "vehicle_db"
MONGO_COLLECTION = "detections"

# MySQL (SQL with JSON support)
MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "KuNAL!1290") # Change this in Workbench
MYSQL_DB = "vehicle_intelligence"

# ===================== TRAINING =====================
TRAIN_EPOCHS = 50
TRAIN_BATCH_SIZE = 16
TRAIN_IMG_SIZE = 640
TRAIN_PATIENCE = 10

# ===================== TRACKER =====================
MAX_AGE = 30            # Frames to keep lost track
N_INIT = 3              # Hits before track confirmed
MAX_COSINE_DISTANCE = 0.3

# ===================== STABILIZATION =====================
PLATE_HISTORY_SIZE = 10   # Number of OCR readings to keep per vehicle
STABILITY_THRESHOLD = 3   # Minimum occurrences for majority vote

# ===================== PREPROCESSING =====================
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_SIZE = (8, 8)
TARGET_BRIGHTNESS = 130

# ===================== EDGE OPTIMIZATION =====================
ONNX_OPSET = 12
QUANTIZE = True
