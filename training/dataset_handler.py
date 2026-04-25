"""
Dataset Handler
================
Handles ZIP upload, extraction, format detection, and YOLO conversion.
"""
import os, shutil, zipfile, yaml, glob, json, csv, logging
from pathlib import Path
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DATASET_DIR

logger = logging.getLogger(__name__)


class DatasetHandler:
    def __init__(self, dataset_dir=None):
        self.dataset_dir = dataset_dir or DATASET_DIR
        self.extracted_dir = None

    def extract_zip(self, zip_path: str) -> str:
        extract_to = os.path.join(self.dataset_dir, "extracted")
        if os.path.exists(extract_to):
            shutil.rmtree(extract_to)
        os.makedirs(extract_to, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_to)
        # If there's a single root folder inside, use that
        contents = os.listdir(extract_to)
        if len(contents) == 1 and os.path.isdir(os.path.join(extract_to, contents[0])):
            self.extracted_dir = os.path.join(extract_to, contents[0])
        else:
            self.extracted_dir = extract_to
        logger.info(f"Extracted to: {self.extracted_dir}")
        return self.extracted_dir

    def detect_format(self) -> str:
        if self.extracted_dir is None:
            raise ValueError("No dataset extracted yet")
        # Check for YOLO format (images/ + labels/ or *.txt next to images)
        labels_dir = None
        for name in ["labels", "label", "Labels"]:
            p = os.path.join(self.extracted_dir, name)
            if os.path.isdir(p):
                labels_dir = p; break
        if labels_dir:
            txts = glob.glob(os.path.join(labels_dir, "**", "*.txt"), recursive=True)
            if txts:
                return "yolo"
        # Check for COCO JSON
        for f in glob.glob(os.path.join(self.extracted_dir, "**", "*.json"), recursive=True):
            try:
                with open(f) as fh:
                    data = json.load(fh)
                if "annotations" in data and "images" in data:
                    return "coco"
            except: pass
        # Check for VOC XML
        xmls = glob.glob(os.path.join(self.extracted_dir, "**", "*.xml"), recursive=True)
        if xmls:
            return "voc"
        # Check for CSV
        csvs = glob.glob(os.path.join(self.extracted_dir, "**", "*.csv"), recursive=True)
        if csvs:
            return "csv"
        return "unknown"

    def convert_to_yolo(self, fmt: str) -> str:
        if fmt == "yolo":
            return self.extracted_dir
        yolo_dir = os.path.join(self.dataset_dir, "yolo_format")
        os.makedirs(os.path.join(yolo_dir, "images", "train"), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, "labels", "train"), exist_ok=True)
        if fmt == "coco":
            self._convert_coco(yolo_dir)
        elif fmt == "voc":
            self._convert_voc(yolo_dir)
        elif fmt == "csv":
            self._convert_csv(yolo_dir)
        else:
            logger.warning("Unknown format, copying images only")
            self._copy_images_only(yolo_dir)
        self.extracted_dir = yolo_dir
        return yolo_dir

    def _convert_coco(self, yolo_dir):
        import json
        json_files = glob.glob(os.path.join(self.extracted_dir, "**", "*.json"), recursive=True)
        for jf in json_files:
            with open(jf) as f:
                data = json.load(f)
            if "annotations" not in data: continue
            id_to_file = {img["id"]: img for img in data.get("images", [])}
            for ann in data["annotations"]:
                img_info = id_to_file.get(ann["image_id"])
                if not img_info: continue
                iw, ih = img_info["width"], img_info["height"]
                x, y, w, h = ann["bbox"]
                cx = (x + w/2) / iw; cy = (y + h/2) / ih
                nw = w / iw; nh = h / ih
                cat_id = ann.get("category_id", 0)
                fname = Path(img_info["file_name"]).stem
                lbl_path = os.path.join(yolo_dir, "labels", "train", f"{fname}.txt")
                with open(lbl_path, "a") as lf:
                    lf.write(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
                # Copy image
                src = self._find_image(img_info["file_name"])
                if src:
                    dst = os.path.join(yolo_dir, "images", "train", img_info["file_name"])
                    if not os.path.exists(dst):
                        shutil.copy2(src, dst)

    def _convert_voc(self, yolo_dir):
        import xml.etree.ElementTree as ET
        xmls = glob.glob(os.path.join(self.extracted_dir, "**", "*.xml"), recursive=True)
        classes = set()
        for xf in xmls:
            tree = ET.parse(xf)
            root = tree.getroot()
            size = root.find("size")
            if size is None: continue
            iw = int(size.find("width").text)
            ih = int(size.find("height").text)
            fname = root.find("filename").text
            stem = Path(fname).stem
            for obj in root.findall("object"):
                cls = obj.find("name").text
                classes.add(cls)
                bb = obj.find("bndbox")
                x1 = float(bb.find("xmin").text); y1 = float(bb.find("ymin").text)
                x2 = float(bb.find("xmax").text); y2 = float(bb.find("ymax").text)
                cx = ((x1+x2)/2)/iw; cy = ((y1+y2)/2)/ih
                nw = (x2-x1)/iw; nh = (y2-y1)/ih
                lbl_path = os.path.join(yolo_dir, "labels", "train", f"{stem}.txt")
                cls_list = sorted(classes)
                cid = cls_list.index(cls) if cls in cls_list else 0
                with open(lbl_path, "a") as lf:
                    lf.write(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
            src = self._find_image(fname)
            if src:
                shutil.copy2(src, os.path.join(yolo_dir, "images", "train", fname))

    def _convert_csv(self, yolo_dir):
        csvs = glob.glob(os.path.join(self.extracted_dir, "**", "*.csv"), recursive=True)
        for cf in csvs:
            with open(cf) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        fname = row.get("filename",""); iw = int(row.get("width",1))
                        ih = int(row.get("height",1))
                        x1 = float(row.get("xmin",0)); y1 = float(row.get("ymin",0))
                        x2 = float(row.get("xmax",0)); y2 = float(row.get("ymax",0))
                        cls = row.get("class","0")
                        cx = ((x1+x2)/2)/iw; cy = ((y1+y2)/2)/ih
                        nw = (x2-x1)/iw; nh = (y2-y1)/ih
                        stem = Path(fname).stem
                        lbl_path = os.path.join(yolo_dir,"labels","train",f"{stem}.txt")
                        with open(lbl_path,"a") as lf:
                            lf.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
                        src = self._find_image(fname)
                        if src:
                            shutil.copy2(src, os.path.join(yolo_dir,"images","train",fname))
                    except: pass

    def _copy_images_only(self, yolo_dir):
        exts = ["*.jpg","*.jpeg","*.png","*.bmp"]
        for ext in exts:
            for f in glob.glob(os.path.join(self.extracted_dir,"**",ext), recursive=True):
                shutil.copy2(f, os.path.join(yolo_dir,"images","train",os.path.basename(f)))

    def _find_image(self, filename):
        for f in glob.glob(os.path.join(self.extracted_dir,"**",filename), recursive=True):
            return f
        return None

    def generate_data_yaml(self, class_names=None, yolo_dir=None) -> str:
        d = yolo_dir or self.extracted_dir
        if class_names is None:
            class_names = ["license_plate"]
        yaml_path = os.path.join(d, "data.yaml")
        data = {
            "path": os.path.abspath(d),
            "train": "images/train", "val": "images/train",
            "nc": len(class_names), "names": class_names
        }
        with open(yaml_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        logger.info(f"Generated data.yaml at {yaml_path}")
        return yaml_path

    def prepare_dataset(self, zip_path: str, class_names=None) -> str:
        self.extract_zip(zip_path)
        fmt = self.detect_format()
        logger.info(f"Detected format: {fmt}")
        yolo_dir = self.convert_to_yolo(fmt)
        yaml_path = self.generate_data_yaml(class_names, yolo_dir)
        return yaml_path
