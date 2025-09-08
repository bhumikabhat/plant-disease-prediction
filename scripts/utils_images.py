import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

def list_class_dirs(root: Path) -> List[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir()])

def list_images_in_dir(dir_path: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    return sorted([p for p in dir_path.iterdir() if p.suffix.lower() in exts])

def load_image_cv2(path: Path, img_size: Tuple[int, int], color_mode: str = "rgb") -> np.ndarray:
    """Load image with OpenCV and resize; returns float32 array in [0,1]."""
    if color_mode == "grayscale":
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # HxW
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.resize(img, (img_size[1], img_size[0]), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)  # HxWx1
    else:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size[1], img_size[0]), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
    return img

def compute_channel_stats(image_paths: List[Path], img_size: Tuple[int, int], color_mode: str = "rgb", sample_limit: int = 200) -> Dict[str, List[float]]:
    """Compute per-channel mean and std on a subset for normalization."""
    if not image_paths:
        return {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    
    sample = image_paths if len(image_paths) <= sample_limit else random.sample(image_paths, sample_limit)
    print(f"Computing normalization stats from {len(sample)} sample images...")
    
    acc = []
    failed_count = 0
    
    for i, p in enumerate(sample):
        try:
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  Processing image {i + 1}/{len(sample)}... ({p.name})")
            
            arr = load_image_cv2(p, img_size, color_mode)
            acc.append(arr)
        except Exception as e:
            failed_count += 1
            print(f"  Warning: Failed to load {p.name}: {e}")
            continue
    
    if not acc:
        print("  Warning: No images could be loaded, using default normalization")
        return {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    
    if failed_count > 0:
        print(f"  Note: {failed_count} images failed to load")
    
    print("  Computing statistics...")
    arr = np.stack(acc, axis=0)  # N,H,W,C
    mean = arr.mean(axis=(0,1,2)).tolist()
    std = arr.std(axis=(0,1,2)).tolist()
    
    # Prevent tiny std
    std = [s if s > 1e-6 else 1.0 for s in std]
    
    print(f"  ✅ Computed stats from {len(acc)} images")
    print(f"     Mean: {[f'{m:.3f}' for m in mean]}")
    print(f"     Std:  {[f'{s:.3f}' for s in std]}")
    
    return {"mean": mean, "std": std}

def normalize_image(img: np.ndarray, mean: List[float], std: List[float]) -> np.ndarray:
    return (img - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)

def save_json(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)
