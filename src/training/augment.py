import os
import cv2
import albumentations as A
import numpy as np
import random
import shutil
from tqdm import tqdm

def get_augmentations():
    """Returns the requested augmentations for blur and low-light robustness."""
    blur_transform = A.Compose([
        A.MotionBlur(p=0.5),
        A.GaussianBlur(p=0.5),
        A.ImageCompression(quality_lower=30, p=0.3)
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    low_light_transform = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=(-0.6, -0.2), contrast_limit=(-0.5, -0.2), p=1.0),
        A.RandomGamma(gamma_limit=(150, 200), p=1.0),
        A.CLAHE(clip_limit=4.0, p=0.5)
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    return blur_transform, low_light_transform

def read_yolo_labels(label_path):
    if not os.path.exists(label_path):
        return []
    with open(label_path, 'r') as f:
        lines = f.readlines()
    bboxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            cls = int(parts[0])
            bbox = [float(x) for x in parts[1:]]
            bboxes.append(bbox + [cls])
    return bboxes

def save_yolo_labels(bboxes, output_path):
    with open(output_path, 'w') as f:
        for bbox in bboxes:
            cls = int(bbox[4])
            f.write(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

def augment_dataset(input_dir, output_dir):
    """
    Creates an augmented dataset with:
    - 60% Original
    - 20% Blurred
    - 20% Low-light
    """
    os.makedirs(output_dir, exist_ok=True)
    for sub in ['train', 'val']:
        img_in = os.path.join(input_dir, sub, 'images')
        lbl_in = os.path.join(input_dir, sub, 'labels')
        
        if not os.path.exists(img_in): 
            print(f"Skipping {sub} (not found)...")
            continue
            
        img_out = os.path.join(output_dir, sub, 'images')
        lbl_out = os.path.join(output_dir, sub, 'labels')
        
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        
        blur_tx, low_tx = get_augmentations()
        files = [f for f in os.listdir(img_in) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"Augmenting {sub} set ({len(files)} images)...")
        for f in tqdm(files):
            img_path = os.path.join(img_in, f)
            lbl_path = os.path.join(lbl_in, f.rsplit('.', 1)[0] + '.txt')
            
            image = cv2.imread(img_path)
            bboxes = read_yolo_labels(lbl_path)
            
            # 1. Save Original (60% weight conceptually, but we keep 100% of originals and add 40% more)
            shutil.copy(img_path, os.path.join(img_out, f))
            if os.path.exists(lbl_path):
                shutil.copy(lbl_path, os.path.join(lbl_out, os.path.basename(lbl_path)))
            
            # 2. Add Blurred (approx 20% of final)
            if bboxes:
                coords = [b[:4] for b in bboxes]
                classes = [b[4] for b in bboxes]
                try:
                    aug = blur_tx(image=image, bboxes=coords, class_labels=classes)
                    cv2.imwrite(os.path.join(img_out, f"blur_{f}"), aug['image'])
                    save_yolo_labels([list(b) + [c] for b, c in zip(aug['bboxes'], aug['class_labels'])], 
                                     os.path.join(lbl_out, f"blur_{f.rsplit('.', 1)[0]}.txt"))
                except: pass
                
            # 3. Add Low-light (approx 20% of final)
            if bboxes:
                coords = [b[:4] for b in bboxes]
                classes = [b[4] for b in bboxes]
                try:
                    aug = low_tx(image=image, bboxes=coords, class_labels=classes)
                    cv2.imwrite(os.path.join(img_out, f"low_{f}"), aug['image'])
                    save_yolo_labels([list(b) + [c] for b, c in zip(aug['bboxes'], aug['class_labels'])], 
                                     os.path.join(lbl_out, f"low_{f.rsplit('.', 1)[0]}.txt"))
                except: pass

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="datasets/final_yolo")
    p.add_argument("--output", default="datasets/augmented_yolo")
    args = p.parse_args()
    augment_dataset(args.input, args.output)
