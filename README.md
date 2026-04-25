# 🚗 Vehicle Intelligence System

A complete AI/ML pipeline for vehicle detection, license plate recognition, and tracking.

## Features

- **Vehicle Detection**: YOLOv8n pretrained on COCO
- **License Plate Detection**: Fine-tuned YOLOv8n with heuristic fallback
- **OCR**: EasyOCR with multi-variant preprocessing
- **Tracking**: Deep SORT for consistent vehicle IDs
- **Plate Stabilization**: Hybrid confidence + majority voting
- **Database**: SQLite with full CRUD and indexing
- **API**: FastAPI REST backend
- **UI**: Streamlit interactive dashboard
- **Edge Optimization**: ONNX export + INT8 quantization

## Project Structure

```
├── config.py                    # Central configuration
├── pipeline.py                  # Main inference pipeline
├── export_model.py              # ONNX export & quantization
├── requirements.txt             # Dependencies
├── src/
│   ├── core/
│   │   ├── detector.py          # YOLOv8 vehicle & plate detection
│   │   ├── ocr.py               # EasyOCR plate reader
│   │   └── tracker.py           # Deep SORT tracker
│   ├── utils/
│   │   ├── preprocessor.py      # CLAHE, brightness normalization
│   │   └── stabilizer.py        # Plate text stabilization
│   ├── database/
│   │   └── sqlite_db.py           # SQLite integration
│   ├── api/
│   │   └── main.py              # FastAPI backend
│   └── ui/
│       └── app.py               # Streamlit frontend
├── training/
│   ├── dataset_handler.py       # ZIP extraction & format conversion
│   └── train.py                 # YOLOv8 training script
├── weights/                     # Model weights (auto-created)
├── datasets/                    # Extracted datasets (auto-created)
├── uploads/                     # Uploaded files (auto-created)
├── results/                     # Output results (auto-created)
└── exports/                     # ONNX exports (auto-created)
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Database
This system uses a lightweight local **SQLite** database (`results/vehicle_db.sqlite`). There is no need to install Docker or MongoDB; it works out-of-the-box!

### 3. Start the API

```bash
cd "c:\Users\hp\Music\New folder"
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Start the UI

```bash
streamlit run src/ui/app.py
```

## Usage

### Command-Line Inference

```bash
# Single image
python pipeline.py test_image.jpg

# Video file
python pipeline.py video.mp4

# Without MongoDB
python pipeline.py test_image.jpg --no-db
```

### Training from ZIP

```bash
python -m training.train --zip dataset.zip --classes license_plate --epochs 50
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/detect` | POST | Upload image/video for detection |
| `/train` | POST | Upload dataset ZIP for training |
| `/detections` | GET | Query stored detections |
| `/stats` | GET | System statistics |
| `/health` | GET | Health check |

### Export to ONNX

```bash
python export_model.py --weights weights/plate_detector_best.pt --quantize --benchmark
```

## JSON Output Format

```json
{
    "vehicle_id": 1,
    "vehicle_type": "car",
    "plate_detected": true,
    "plate_text": "MH12AB1234",
    "final_plate": "MH12AB1234",
    "plate_candidates": [
        {"text": "MH12AB1234", "confidence": 0.91}
    ],
    "confidence": 0.87,
    "vehicle_bbox": [100, 200, 400, 500],
    "plate_bbox": [150, 400, 300, 450],
    "timestamp": "2026-04-24 23:34:00",
    "source": "real_time",
    "image_name": "test.jpg"
}
```

## MongoDB

- **Database**: `vehicle_db`
- **Collection**: `detections`
- **Indexes**: `plate_text`, `timestamp`, `vehicle_id`, `image_name`

## Robustness

The system handles harsh environments through:
- **CLAHE**: Low-light contrast enhancement
- **Brightness Normalization**: Handles over/under-exposure
- **Multi-variant OCR**: 5 preprocessing strategies per plate
- **Plate Stabilization**: Prevents text flickering across frames
- **Strong Training Augmentation**: Blur, noise, glare, mosaic, mixup
