import os
import cv2
import json
import shutil
import random
import albumentations as A
import torch
from tqdm import tqdm
from ultralytics import YOLO

# Configuration
BASE_DIR = os.getcwd()
IMAGE_DIR = r"C:\Users\hp\OneDrive\Attachments\images"
LABEL_DIR = r"C:\Users\hp\OneDrive\Attachments\labels"
OUTPUT_DIR = os.path.join(BASE_DIR, "datasets", "final_training")
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Augmentation Pipeline: Focus on Blur and Low-Light Robustness
transform = A.Compose([
    A.MotionBlur(p=0.4), # Increased probability
    A.GaussianBlur(blur_limit=(3, 7), p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.6), # Aggressive
    A.RandomGamma(gamma_limit=(60, 150), p=0.5),
    A.CLAHE(clip_limit=4.0, p=0.4),
    A.HueSaturationValue(h_shift_limit=20, s_shift_limit=30, v_shift_limit=20, p=0.5),
    A.ImageCompression(quality_lower=30, p=0.3)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def convert_to_yolo(json_data, img_w, img_h):
    yolo_labels = []
    for obj in json_data:
        # Assuming class_id 1 is plate, we map it to 0 for our single-class detector
        cls_id = 0 
        x = obj['x']
        y = obj['y']
        w = obj['width']
        h = obj['height']
        
        # Normalize
        cx = (x + w/2) / img_w
        cy = (y + h/2) / img_h
        nw = w / img_w
        nh = h / img_h
        
        yolo_labels.append([cls_id, cx, cy, nw, nh])
    return yolo_labels

def prepare_dataset(sample_limit=None):
    os.makedirs(os.path.join(OUTPUT_DIR, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "train", "labels"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "val", "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "val", "labels"), exist_ok=True)

    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
    if sample_limit:
        image_files = image_files[:sample_limit]
    
    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    print(f"Processing {len(image_files)} images (Train: {len(train_files)}, Val: {len(val_files)})...")

    for f_list, split in [(train_files, "train"), (val_files, "val")]:
        for f in tqdm(f_list, desc=f"Preparing {split}"):
            img_path = os.path.join(IMAGE_DIR, f)
            json_path = os.path.join(LABEL_DIR, f.rsplit('.', 1)[0] + ".json")
            
            if not os.path.exists(json_path):
                continue
                
            img = cv2.imread(img_path)
            if img is None: continue
            h, w = img.shape[:2]
            
            with open(json_path, 'r') as jf:
                json_data = json.load(jf)
            
            yolo_boxes = convert_to_yolo(json_data, w, h)
            
            # Original Image & Label
            img_out_path = os.path.join(OUTPUT_DIR, split, "images", f)
            lbl_out_path = os.path.join(OUTPUT_DIR, split, "labels", f.rsplit('.', 1)[0] + ".txt")
            
            cv2.imwrite(img_out_path, img)
            with open(lbl_out_path, "w") as lf:
                for b in yolo_boxes:
                    lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")
            
            # Augmentation (only for training set)
            if split == "train":
                try:
                    # Filter boxes to ensure they are valid for Albumentations (within 0-1)
                    valid_boxes = []
                    valid_classes = []
                    for b in yolo_boxes:
                        if 0 < b[1] < 1 and 0 < b[2] < 1:
                            valid_boxes.append(b[1:])
                            valid_classes.append(b[0])
                    
                    if valid_boxes:
                        augmented = transform(image=img, bboxes=valid_boxes, class_labels=valid_classes)
                        aug_img = augmented['image']
                        aug_boxes = augmented['bboxes']
                        aug_classes = augmented['class_labels']
                        
                        aug_f = "aug_" + f
                        aug_img_path = os.path.join(OUTPUT_DIR, split, "images", aug_f)
                        aug_lbl_path = os.path.join(OUTPUT_DIR, split, "labels", aug_f.rsplit('.', 1)[0] + ".txt")
                        
                        cv2.imwrite(aug_img_path, aug_img)
                        with open(aug_lbl_path, "w") as lf:
                            for c, b in zip(aug_classes, aug_boxes):
                                lf.write(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n")
                except Exception as e:
                    # Skip if augmentation fails for a specific image
                    continue

    # Create data.yaml
    yaml_content = f"""
path: {OUTPUT_DIR}
train: train/images
val: val/images

names:
  0: license_plate
"""
    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as yf:
        yf.write(yaml_content)
    
    print(f"Dataset prepared at {OUTPUT_DIR}")

def train_model():
    print(f"Starting YOLOv8 training on {DEVICE}...")
    model = YOLO("yolov8n.pt")  # Start from pretrained nano (fastest)
    results = model.train(
        data=os.path.join(OUTPUT_DIR, "data.yaml"),
        epochs=50, # Sufficient for convergence on a single class
        imgsz=416, # Balanced speed/accuracy (faster than 640)
        batch=-1,  # Auto-batch size based on GPU memory
        device=DEVICE,
        workers=4,
        patience=10, # Early stopping to save time
        name="robust_plate_detector",
        exist_ok=True
    )
    print("Training complete.")
    
    # Copy the best model to our project models directory
    best_model_src = os.path.join(BASE_DIR, "runs", "detect", "license_plate_detector_fast", "weights", "best.pt")
    if os.path.exists(best_model_src):
        dest = os.path.join(BASE_DIR, "models", "license_plate_v2.pt")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(best_model_src, dest)
        print(f"New model saved to {dest}")

if __name__ == "__main__":
    # Import torch here to check CUDA
    import torch
    
    # Process the full dataset
    prepare_dataset(sample_limit=None) 
    train_model()
