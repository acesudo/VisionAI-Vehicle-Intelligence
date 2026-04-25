"""
OCR (Automatic Number Plate Recognition) Module
=================================================
Uses EasyOCR with custom preprocessing for robust
plate text extraction in harsh environments.
"""

import cv2
import numpy as np
import re
import logging
from typing import Optional, Tuple, Dict
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import OCR_LANGUAGES, OCR_GPU

logger = logging.getLogger(__name__)


class PlateOCR:
    """
    OCR engine for license plate text recognition.
    Uses EasyOCR with multiple preprocessing strategies.
    """

    def __init__(self, languages=None, use_gpu=None):
        self.languages = languages or OCR_LANGUAGES
        self.use_gpu = use_gpu if use_gpu is not None else OCR_GPU
        self._reader = None

    @property
    def reader(self):
        """Lazy-load EasyOCR reader."""
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(
                self.languages, gpu=self.use_gpu
            )
            logger.info("EasyOCR reader initialized")
        return self._reader

    def preprocess_plate(self, plate_crop: np.ndarray) -> list:
        """
        Generate multiple preprocessed versions of the plate crop
        for multi-attempt OCR to maximize accuracy.
        """
        if plate_crop is None or plate_crop.size == 0:
            return []

        variants = []

        # 1. Original (resized)
        resized = self._resize_plate(plate_crop)
        variants.append(resized)

        # 2. Grayscale + CLAHE
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        variants.append(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR))

        # 3. Bilateral filter + threshold
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(
            filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        variants.append(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR))

        # 4. Inverted threshold (for dark plates with light text)
        inverted = cv2.bitwise_not(thresh)
        variants.append(cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR))

        # 5. Morphological cleaning
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        variants.append(cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR))

        # 6. Gamma correction (for Glare/Over-exposure)
        gamma = 0.5
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255
                         for i in np.arange(0, 256)]).astype("uint8")
        gamma_corr = cv2.LUT(resized, table)
        variants.append(gamma_corr)

        # 7. Adaptive Thresholding with Shadow Balancing
        gray_orig = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        shadow_corr = cv2.adaptiveThreshold(gray_orig, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        variants.append(cv2.cvtColor(shadow_corr, cv2.COLOR_GRAY2BGR))

        # 8. Contrast Stretching (Normalization)
        stretched = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
        variants.append(stretched)

        # 9. Morphological Top-Hat (Extracts small text from background)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        variants.append(cv2.cvtColor(tophat, cv2.COLOR_GRAY2BGR))

        # 10. Super-Resolution Upscaling (Extra "Model" Step)
        sr = cv2.resize(resized, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
        variants.append(sr)

        # 11. Laplacian Sharpening (High detail)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = cv2.convertScaleAbs(laplacian)
        variants.append(cv2.cvtColor(laplacian, cv2.COLOR_GRAY2BGR))

        return variants

    def _resize_plate(self, plate: np.ndarray,
                      target_width: int = 300) -> np.ndarray:
        """Resize plate to a standard width for consistent OCR."""
        h, w = plate.shape[:2]
        if w == 0:
            return plate
        scale = target_width / w
        new_h = int(h * scale)
        return cv2.resize(plate, (target_width, new_h),
                          interpolation=cv2.INTER_CUBIC)

    def read_plate(self, plate_crop: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Read plate text from a cropped plate image.
        Tries multiple preprocessing variants and returns the best result.

        Returns:
            (plate_text, confidence) or (None, 0.0) if OCR fails
        """
        if plate_crop is None or plate_crop.size == 0:
            return None, 0.0

        try:
            variants = self.preprocess_plate(plate_crop)
            if not variants:
                return None, 0.0

            best_text = None
            best_confidence = 0.0
            best_score = 0.0

            # Add rotated variants for tilted plates
            rotation_variants = []
            for angle in [-10, -5, 5, 10]:
                (h, w) = variants[0].shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(variants[0], M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                rotation_variants.append(rotated)
            
            all_variants = variants + rotation_variants

            for i, variant in enumerate(all_variants):
                results = self.reader.readtext(
                    variant,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.",
                    paragraph=False,
                    min_size=10,
                    text_threshold=0.2,
                    low_text=0.3,
                    width_ths=0.7, # Increased to better handle gaps/dashes
                    slope_ths=0.2,
                    add_margin=0.2
                )

                if not results:
                    continue

                # Combine all text segments
                texts = []
                confidences = []
                for (bbox, text, conf) in results:
                    cleaned = self._clean_text(text)
                    if cleaned:
                        texts.append(cleaned)
                        confidences.append(conf)

                if texts:
                    combined = "".join(texts)
                    # Count alphanumeric to favor real plate text over noise
                    alnum_count = len([c for c in combined if c.isalnum()])
                    avg_conf = sum(confidences) / len(confidences)

                    # Weighted score: heavily favors longer strings and higher confidence
                    score = avg_conf * (alnum_count ** 2) # Stronger weight on length

                    if score > best_score and len(combined) >= 3:
                        best_text = combined
                        best_score = score
                        best_confidence = avg_conf
                    
                    # EARLY EXIT: If confidence is extremely high AND format looks valid
                    if avg_conf > 0.95 and self.validate_plate_format(combined):
                        break

            if best_text:
                refined = self.refine_plate_text(best_text)
                return refined, round(best_confidence, 4)
            else:
                return "UNKNOWN", 0.0

        except Exception as e:
            logger.error(f"OCR error: {e}")
            return "UNKNOWN", 0.0

    def refine_plate_text(self, text: str) -> str:
        """
        Rule-based post-processing for high accuracy.
        Cleans whitespace and standardizes common OCR character swaps.
        """
        if not text or text == "UNKNOWN":
            return text
            
        # Clean text: remove whitespace but preserve symbols
        text = text.replace(" ", "").upper()
        
        # We preserve the original characters now and don't do hard positional swaps
        # to avoid confusing the user with "random" corrections.
        
        return text

    def read_plate_with_bbox(self, image: np.ndarray) -> Tuple[str, float, Optional[list]]:
        """
        Runs OCR on the original image and returns the best text, confidence, and its bounding box.
        Used as a fallback when plate detection fails.
        Combines multi-line text segments while ignoring unrelated text like timestamps.
        """
        if image is None or image.size == 0:
            return "UNKNOWN", 0.0, None
        
        try:
            results = self.reader.readtext(
                image,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.",
                paragraph=False
            )
            if not results:
                return "UNKNOWN", 0.0, None
                
            # Filter results: Keep only those that look like plate parts (alphanumeric, short)
            # and are NOT timestamps (e.g. contain / or :)
            filtered_results = []
            for (box, text, conf) in results:
                cleaned = self._clean_text(text)
                # Ignore timestamp-like text or very long strings
                if len(cleaned) < 2 or len(cleaned) > 12:
                    continue
                if any(c in text for c in [":", "/", "."]):
                    # If it has a lot of dots/slashes, it might be a date/time
                    if len(re.findall(r'[0-9]', text)) > 6:
                        continue
                
                filtered_results.append((box, cleaned, conf))

            if not filtered_results:
                return "UNKNOWN", 0.0, None

            # Sort by confidence and pick the best one as the "anchor"
            # Then find others that are vertically aligned with it
            filtered_results.sort(key=lambda x: x[2], reverse=True)
            anchor_box, anchor_text, anchor_conf = filtered_results[0]
            
            anchor_x1 = min(p[0] for p in anchor_box)
            anchor_w = max(p[0] for p in anchor_box) - anchor_x1
            
            final_text_parts = [(anchor_box, anchor_text, anchor_conf)]
            
            for i in range(1, len(filtered_results)):
                box, text, conf = filtered_results[i]
                x1 = min(p[0] for p in box)
                w = max(p[0] for p in box) - x1
                
                # Check if it's horizontally aligned with the anchor (multi-line plate)
                # Usually horizontally overlapping significantly
                overlap = min(anchor_x1 + anchor_w, x1 + w) - max(anchor_x1, x1)
                if overlap > 0.5 * min(anchor_w, w):
                    final_text_parts.append((box, text, conf))

            # Re-sort final parts by Y coordinate (top to bottom)
            final_text_parts.sort(key=lambda x: min(p[1] for p in x[0]))
            
            combined_text = "".join(p[1] for p in final_text_parts)
            avg_conf = sum(p[2] for p in final_text_parts) / len(final_text_parts)
            
            min_x = min(min(p[0] for p in pt[0]) for pt in final_text_parts)
            min_y = min(min(p[1] for p in pt[0]) for pt in final_text_parts)
            max_x = max(max(p[0] for p in pt[0]) for pt in final_text_parts)
            max_y = max(max(p[1] for p in pt[0]) for pt in final_text_parts)
            
            return combined_text, float(avg_conf), [int(min_x), int(min_y), int(max_x), int(max_y)]
            
        except Exception as e:
            logger.error(f"OCR bbox error: {e}")
            return "UNKNOWN", 0.0, None

    def _clean_text(self, text: str) -> str:
        """
        Clean OCR output:
        - Remove whitespace and special characters
        - Keep only alphanumeric characters
        - Convert to uppercase
        """
        if not text:
            return ""
        # Remove everything except alphanumeric, dash, and dot
        cleaned = re.sub(r'[^A-Za-z0-9\-.]', '', text)
        return cleaned.upper()

    def validate_plate_format(self, plate_text: str) -> bool:
        """
        Basic validation of plate text format.
        Plates should be 4-15 characters, alphanumeric.
        """
        if not plate_text or plate_text == "UNKNOWN":
            return False
        if len(plate_text) < 4 or len(plate_text) > 15:
            return False
        if not re.match(r'^[A-Z0-9]+$', plate_text):
            return False
        return True

    def read_plate_with_validation(self, plate_crop: np.ndarray) -> Dict:
        """
        Read plate and return structured result with validation.
        """
        text, confidence = self.read_plate(plate_crop)

        is_valid = self.validate_plate_format(text) if text else False

        return {
            "text": text,
            "confidence": confidence,
            "is_valid": is_valid
        }
