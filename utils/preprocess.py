import cv2
import numpy as np
from config import IMAGE_SIZE

def preprocess_image(image_bytes):
    """
    Decodes raw image bytes, resizes to configured IMAGE_SIZE,
    and normalizes pixel values to [0, 1].
    """
    if not image_bytes:
        raise ValueError("Empty image data provided.")
    
    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Failed to decode image. Ensure the file is a valid image format.")
    
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    return img