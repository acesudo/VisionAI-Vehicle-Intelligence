import pandas as pd
import json
import os

def generate_efficiency_json(csv_path, output_path):
    try:
        # Read the training results
        df = pd.read_csv(csv_path)
        # Strip whitespace from columns
        df.columns = [c.strip() for c in df.columns]
        
        # Get the last (best) epoch results
        last_epoch = df.iloc[-1]
        
        efficiency = {
            "model_info": {
                "task": "license_plate_detection",
                "status": "complete",
                "total_epochs": int(last_epoch['epoch'])
            },
            "efficiency_metrics": {
                "mAP50": round(float(last_epoch['metrics/mAP50(B)']), 4),
                "mAP50_95": round(float(last_epoch['metrics/mAP50-95(B)']), 4),
                "precision": round(float(last_epoch['metrics/precision(B)']), 4),
                "recall": round(float(last_epoch['metrics/recall(B)']), 4)
            },
            "test_cases": {
                "total_validation_images": "Calculated from dataset",
                "box_loss_efficiency": round(float(last_epoch['val/box_loss']), 4),
                "class_loss_efficiency": round(float(last_epoch['val/cls_loss']), 4)
            },
            "system_performance": {
                "last_epoch_time_sec": round(float(last_epoch['time']), 2),
                "efficiency_score": f"{round(float(last_epoch['metrics/mAP50(B)']) * 100, 2)}%"
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(efficiency, f, indent=4)
        
        print(f"Efficiency report generated: {output_path}")
        return True
    except Exception as e:
        print(f"Failed to generate JSON: {e}")
        return False

if __name__ == "__main__":
    csv = r"c:\Users\hp\Music\New folder\runs\detect\license_plate_detector\results.csv"
    output = r"c:\Users\hp\Music\New folder\runs\detect\license_plate_detector\efficiency.json"
    generate_efficiency_json(csv, output)
