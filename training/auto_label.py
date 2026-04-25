import os
import cv2
import json
import shutil
from tqdm import tqdm
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline import VehicleIntelligencePipeline
from config import VEHICLE_CLASSES

def auto_label_dataset(input_dir, output_dir):
    pipe = VehicleIntelligencePipeline()
    os.makedirs(output_dir, exist_ok=True)
    
    img_out = os.path.join(output_dir, "train", "images")
    lbl_out = os.path.join(output_dir, "train", "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    
    # Map vehicle types to IDs
    # YOLO COCO: car=2, motorcycle=3, bus=5, truck=7
    # For custom training, we might want a simpler mapping if we are training a plate detector
    # But here we'll follow COCO or just use 0 for "license_plate"
    
    files = [f for f in os.listdir(input_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:100]
    print(f"Auto-labeling {len(files)} images (Sample mode)...")
    
    for f in tqdm(files):
        img_path = os.path.join(input_dir, f)
        img = cv2.imread(img_path)
        if img is None: continue
        
        h, w = img.shape[:2]
        results = pipe.process_image(img, image_name=f)
        
        labels = []
        vtype_map = {"car": 1, "motorcycle": 2, "bus": 3, "truck": 4}
        
        for r in results:
            # 1. Label the VEHICLE
            vbox = r["vehicle_bbox"]
            vtype = r["vehicle_type"]
            vcls = vtype_map.get(vtype, 1) # Default to car if unknown
            
            vx1, vy1, vx2, vy2 = vbox
            vcx = (vx1 + vx2) / 2 / w
            vcy = (vy1 + vy2) / 2 / h
            vnw = (vx2 - vx1) / w
            vnh = (vy2 - vy1) / h
            labels.append(f"{vcls} {vcx:.6f} {vcy:.6f} {vnw:.6f} {vnh:.6f}")

            # 2. Label the LICENSE PLATE (class 0)
            if r.get("plate_bbox"):
                pbox = r["plate_bbox"]
                px1, py1, px2, py2 = pbox
                pcx = (px1 + px2) / 2 / w
                pcy = (py1 + py2) / 2 / h
                pnw = (px2 - px1) / w
                pnh = (py2 - py1) / h
                labels.append(f"0 {pcx:.6f} {pcy:.6f} {pnw:.6f} {pnh:.6f}")
        
        if labels:
            # Copy image
            shutil.copy(img_path, os.path.join(img_out, f))
            # Save labels
            lbl_path = os.path.join(lbl_out, f.rsplit('.', 1)[0] + ".txt")
            with open(lbl_path, "w") as lf:
                lf.write("\n".join(labels))

if __name__ == "__main__":
    auto_label_dataset("datasets/extracted_raw/images", "datasets/auto_labeled")
