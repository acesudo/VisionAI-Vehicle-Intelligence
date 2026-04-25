"""
Training Script
================
Fine-tunes YOLOv8n on uploaded dataset with strong augmentation.
"""
import os, sys, logging, time, json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (WEIGHTS_DIR, TRAIN_EPOCHS, TRAIN_BATCH_SIZE,
                    TRAIN_IMG_SIZE, TRAIN_PATIENCE, EXPORT_DIR, ONNX_OPSET)
from training.dataset_handler import DatasetHandler

logger = logging.getLogger(__name__)


def train_model(data_yaml: str, model_name: str = "yolov8n.pt",
                epochs: int = None, batch: int = None,
                imgsz: int = None, project: str = None) -> dict:
    """
    Train YOLOv8 model with strong data augmentation.
    Returns training metrics and best weights path.
    """
    from ultralytics import YOLO

    epochs = epochs or TRAIN_EPOCHS
    batch = batch or TRAIN_BATCH_SIZE
    imgsz = imgsz or TRAIN_IMG_SIZE
    project = project or os.path.join(WEIGHTS_DIR, "runs")

    logger.info(f"Starting training: {model_name}, epochs={epochs}")

    # Load pretrained model (COCO weights for transfer learning)
    model = YOLO(model_name)

    # Train with strong augmentation for generalization
    t0 = time.time()
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        patience=TRAIN_PATIENCE,
        project=project,
        name="plate_detector",
        exist_ok=True,
        # Strong augmentation for harsh environments
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        shear=5.0, perspective=0.001,
        flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.15,
        copy_paste=0.1,
        # Additional robustness
        erasing=0.3,
        crop_fraction=0.2,
    )
    train_time = round(time.time() - t0, 2)

    # Get best weights path
    best_pt = os.path.join(project, "plate_detector", "weights", "best.pt")
    if os.path.exists(best_pt):
        import shutil
        dest = os.path.join(WEIGHTS_DIR, "plate_detector_best.pt")
        shutil.copy2(best_pt, dest)
        logger.info(f"Best weights saved to {dest}")
    else:
        dest = best_pt

    # Extract metrics
    metrics = {
        "training_time_sec": train_time,
        "epochs": epochs,
        "best_weights": dest,
        "model_size_mb": round(os.path.getsize(dest) / (1024*1024), 2) if os.path.exists(dest) else 0
    }

    # Try to get mAP from results
    try:
        metrics["mAP50"] = float(results.results_dict.get("metrics/mAP50(B)", 0))
        metrics["mAP50_95"] = float(results.results_dict.get("metrics/mAP50-95(B)", 0))
    except:
        pass

    logger.info(f"Training complete: {json.dumps(metrics, indent=2)}")
    return metrics


def export_to_onnx(weights_path: str) -> str:
    """Export trained model to ONNX format for edge deployment."""
    from ultralytics import YOLO
    model = YOLO(weights_path)
    onnx_path = model.export(format="onnx", opset=ONNX_OPSET, simplify=True, half=False)
    logger.info(f"ONNX model exported: {onnx_path}")
    return str(onnx_path)


def train_from_zip(zip_path: str, class_names=None) -> dict:
    """Full pipeline: ZIP → extract → convert → train → export."""
    handler = DatasetHandler()
    yaml_path = handler.prepare_dataset(zip_path, class_names)
    metrics = train_model(yaml_path)
    # Export to ONNX
    try:
        onnx = export_to_onnx(metrics["best_weights"])
        metrics["onnx_path"] = onnx
    except Exception as e:
        logger.warning(f"ONNX export failed: {e}")
    return metrics


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--zip", required=True, help="Path to dataset ZIP")
    p.add_argument("--classes", nargs="+", default=["license_plate"])
    p.add_argument("--epochs", type=int, default=50)
    a = p.parse_args()
    r = train_from_zip(a.zip, a.classes)
    print(json.dumps(r, indent=2))
