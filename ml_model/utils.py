import cv2
import numpy as np

def preprocess_image(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224, 224))
    img_norm = img / 255.0
    img_array = np.expand_dims(img_norm, axis=0)
    return img, img_array

def calculate_birads(prob):
    if prob < 0.2:
        return "BI-RADS 1 (Negative)"
    elif prob < 0.4:
        return "BI-RADS 2 (Benign)"
    elif prob < 0.6:
        return "BI-RADS 3 (Probably Benign)"
    elif prob < 0.8:
        return "BI-RADS 4 (Suspicious)"
    else:
        return "BI-RADS 5 (Highly Suggestive of Malignancy)"