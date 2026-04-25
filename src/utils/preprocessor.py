"""
Image Preprocessor Module
=========================
Handles CLAHE enhancement, brightness normalization, and denoising
for robust performance in low-light, glare, and blur conditions.
"""

import cv2
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import CLAHE_CLIP_LIMIT, CLAHE_TILE_SIZE, TARGET_BRIGHTNESS


class ImagePreprocessor:
    """Preprocesses images for optimal detection in harsh environments."""

    def __init__(self, clip_limit=None, tile_size=None, target_brightness=None):
        self.clip_limit = clip_limit or CLAHE_CLIP_LIMIT
        self.tile_size = tile_size or CLAHE_TILE_SIZE
        self.target_brightness = target_brightness or TARGET_BRIGHTNESS

    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        to enhance contrast in low-light images.
        """
        if len(image.shape) == 2:
            # Grayscale
            clahe = cv2.createCLAHE(
                clipLimit=self.clip_limit, tileGridSize=self.tile_size
            )
            return clahe.apply(image)

        # Convert to LAB color space for better results
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_size
        )
        enhanced_l = clahe.apply(l_channel)

        merged = cv2.merge([enhanced_l, a_channel, b_channel])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def normalize_brightness(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize brightness to target level to handle
        over/under-exposed images.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        current_brightness = np.mean(v)
        if current_brightness == 0:
            return image

        ratio = self.target_brightness / current_brightness
        # Clamp ratio to avoid extreme adjustments
        ratio = np.clip(ratio, 0.5, 2.0)

        v = np.clip(v * ratio, 0, 255).astype(np.uint8)
        hsv = cv2.merge([h, s, v])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def denoise(self, image: np.ndarray, strength: int = 10) -> np.ndarray:
        """Apply non-local means denoising for noisy/low-light images."""
        return cv2.fastNlMeansDenoisingColored(
            image, None, strength, strength, 7, 21
        )

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """Sharpen image to recover detail from blur."""
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)

    def enhance_low_light(self, img: np.ndarray) -> np.ndarray:
        """Best for low light: CLAHE in LAB color space."""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def deblur(self, img: np.ndarray) -> np.ndarray:
        """Simple sharpening to handle blur."""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Hackathon-winning preprocessing pipeline:
        1. Low-light enhancement (CLAHE)
        2. Deblurring (Sharpening)
        """
        if image is None or image.size == 0:
            raise ValueError("Empty or invalid image provided")

        enhanced = self.enhance_low_light(image)
        sharpened = self.deblur(enhanced)
        return sharpened

    def detect_quality(self, image: np.ndarray) -> dict:
        """
        Detects image quality issues like blur and low light.
        Returns a dictionary with scores and boolean flags.
        """
        if image is None:
            return {"error": "Invalid image"}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Blur Detection (Laplacian Variance)
        # Higher score = more sharp, Lower score = more blurry
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_blurry = blur_score < 100  # Threshold can be tuned

        # 2. Brightness Detection (Mean Value)
        brightness_score = np.mean(gray)
        is_low_light = brightness_score < 50
        is_over_exposed = brightness_score > 200

        return {
            "blur_score": round(blur_score, 2),
            "is_blurry": bool(is_blurry),
            "brightness_score": round(brightness_score, 2),
            "is_low_light": bool(is_low_light),
            "is_over_exposed": bool(is_over_exposed),
            "quality_ok": not (is_blurry or is_low_light)
        }

    def preprocess_plate_crop(self, plate_crop: np.ndarray) -> np.ndarray:
        """
        Specialized preprocessing for license plate crops before OCR.
        Applies aggressive enhancement for small, noisy plate images.
        """
        if plate_crop is None or plate_crop.size == 0:
            return plate_crop

        # Resize for better OCR performance
        h, w = plate_crop.shape[:2]
        if w < 200:
            scale = 200 / w
            plate_crop = cv2.resize(
                plate_crop, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        # Convert to grayscale
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

        # CLAHE on grayscale
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)

        # Bilateral filter to reduce noise while keeping edges
        filtered = cv2.bilateralFilter(enhanced, 11, 17, 17)

        # Adaptive thresholding for clean text
        thresh = cv2.adaptiveThreshold(
            filtered, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        return thresh
