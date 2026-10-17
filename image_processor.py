#Image loading & grid resizing
# image_processor.py

import cv2
import numpy as np

def load_and_preprocess_image(image_path: str, target_dim: int) -> np.ndarray:
    """Loads an image, converts to grayscale, and resizes to target_dim x target_dim."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image at path: {image_path}")

    resized_img = cv2.resize(img, (target_dim, target_dim), interpolation=cv2.INTER_AREA)
    return resized_img