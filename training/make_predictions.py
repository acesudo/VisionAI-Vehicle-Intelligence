from ultralytics import YOLO
import json
import os
import glob

def generate_prediction_json(model_path, images_path, output_path):
    try:
        # Load the trained model
        model = YOLO(model_path)
        
        # Find some images to predict on (limit to 10 for the report)
        image_files = glob.glob(os.path.join(images_path, "*.jpg"))[:10]
        
        if not image_files:
            print("No validation images found.")
            return False
            
        all_predictions = []
        
        # Run inference
        results = model(image_files)
        
        for i, r in enumerate(results):
            img_name = os.path.basename(image_files[i])
            boxes = r.boxes.xyxy.tolist()
            scores = r.boxes.conf.tolist()
            classes = r.boxes.cls.tolist()
            
            for j in range(len(boxes)):
                prediction = {
                    "image": img_name,
                    "prediction_id": i + 1,
                    "box_2d": [round(x, 2) for x in boxes[j]],
                    "confidence": round(scores[j], 4),
                    "label": model.names[int(classes[j])],
                    "status": "PASS" if scores[j] > 0.5 else "FAIL"
                }
                all_predictions.append(prediction)
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump({
                "model_version": "v2.0_robust",
                "predictions_count": len(all_predictions),
                "data": all_predictions
            }, f, indent=4)
            
        print(f"Prediction report generated: {output_path}")
        return True
    except Exception as e:
        print(f"Failed to generate prediction JSON: {e}")
        return False

if __name__ == "__main__":
    # Update paths to match your current run
    model_pt = r"c:\Users\hp\Music\New folder\runs\detect\license_plate_detector\weights\best.pt"
    # Fallback path if best.pt is not in that specific run folder
    if not os.path.exists(model_pt):
        model_pt = r"c:\Users\hp\Music\New folder\weights\plate_detector_best.pt"
        
    # We'll use the augmented samples as test cases
    test_imgs = r"c:\Users\hp\Music\New folder\datasets\augmented_sample\train\images"
    output_js = r"c:\Users\hp\Music\New folder\runs\detect\license_plate_detector\prediction.json"
    
    generate_prediction_json(model_pt, test_imgs, output_js)
