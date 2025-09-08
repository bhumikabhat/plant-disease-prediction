import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import argparse
import json

import numpy as np
from tensorflow import keras

from scripts.config import MODEL_PATH, LABELS_JSON, NORMALIZATION_JSON, IMG_SIZE, COLOR_MODE
from scripts.utils_images import load_image_cv2, load_json, normalize_image

def main(image_path: str):
    model = keras.models.load_model(str(MODEL_PATH))

    with open(LABELS_JSON, "r") as f:
        class_names = json.load(f)["class_names"]
    norm = load_json(NORMALIZATION_JSON)

    img = load_image_cv2(Path(image_path), img_size=IMG_SIZE, color_mode=COLOR_MODE)
    
    print(f"[DEBUG] Original image shape: {img.shape}")
    print(f"[DEBUG] Image pixel range: {img.min():.3f} to {img.max():.3f}")
    print(f"[DEBUG] Normalization - mean: {norm['mean']}, std: {norm['std']}")
    
    img_norm = normalize_image(img, norm["mean"], norm["std"])
    
    print(f"[DEBUG] Normalized image range: {img_norm.min():.3f} to {img_norm.max():.3f}")
    print(f"[DEBUG] Normalized image mean: {img_norm.mean():.3f}, std: {img_norm.std():.3f}")
    
    x = np.expand_dims(img_norm, axis=0)  # 1,H,W,C

    probs = model.predict(x, verbose=0)[0]
    
    print(f"[DEBUG] Raw prediction probabilities: {probs}")
    print(f"[DEBUG] Sum of probabilities: {probs.sum():.6f}")
    
    idx = int(np.argmax(probs))
    print(f"Predicted: {class_names[idx]} ({probs[idx]*100:.2f}%)")
    print("Top-3 probabilities")
    top3 = np.argsort(probs)[-3:][::-1]
    for i in top3:
        print(f"{class_names[i]}: {probs[i]*100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict plant disease from a leaf image.")
    parser.add_argument("image", help="Path to the image")
    args = parser.parse_args()
    main(args.image)
