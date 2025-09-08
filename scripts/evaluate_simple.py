import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
from pathlib import Path
import cv2
from scripts.config import PREPARED_ROOT, MODEL_PATH, LABELS_JSON, NORMALIZATION_JSON, IMG_SIZE
from scripts.utils_images import load_json, load_image_cv2

def load_test_images_and_labels():
    """Load test images and their true labels without TensorFlow"""
    test_dir = PREPARED_ROOT / "test"
    images = []
    labels = []
    class_names = []
    
    print("Loading test images...")
    for class_idx, class_dir in enumerate(sorted(test_dir.iterdir())):
        if class_dir.is_dir():
            class_names.append(class_dir.name)
            class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
            
            for img_path in class_images[:100]:  # Limit to 100 per class for speed
                img = load_image_cv2(str(img_path), IMG_SIZE)
                if img is not None:
                    images.append(img)
                    labels.append(class_idx)
            
            print(f"  {class_dir.name}: {len([p for p in class_images[:100] if load_image_cv2(str(p), IMG_SIZE) is not None])} images")
    
    return np.array(images), np.array(labels), class_names

def normalize_images(images, norm_stats):
    """Apply normalization to images"""
    mean = np.array(norm_stats["mean"])
    std = np.array(norm_stats["std"])
    return (images - mean) / std

def simple_evaluate():
    """Evaluate without TensorFlow if possible"""
    print("🔍 Simple Evaluation (TensorFlow-free)")
    print("=" * 50)
    
    # Load normalization stats
    try:
        norm_stats = load_json(NORMALIZATION_JSON)
        print(f"✅ Loaded normalization stats")
    except Exception as e:
        print(f"❌ Could not load normalization stats: {e}")
        return
    
    # Load class names
    try:
        with open(LABELS_JSON, "r") as f:
            labels_data = json.load(f)
        if isinstance(labels_data, dict):
            class_names = labels_data["class_names"]
        else:
            class_names = labels_data
        print(f"✅ Loaded {len(class_names)} classes: {class_names}")
    except Exception as e:
        print(f"❌ Could not load class names: {e}")
        return
    
    # Load test images
    try:
        images, true_labels, found_classes = load_test_images_and_labels()
        print(f"✅ Loaded {len(images)} test images")
        
        if len(images) == 0:
            print("❌ No test images found!")
            return
            
        # Normalize images
        images = normalize_images(images, norm_stats)
        print(f"✅ Applied normalization")
        
    except Exception as e:
        print(f"❌ Could not load test images: {e}")
        return
    
    # Try to load and use TensorFlow model
    try:
        import tensorflow as tf
        from tensorflow import keras
        
        model = keras.models.load_model(str(MODEL_PATH))
        print(f"✅ Loaded TensorFlow model")
        
        # Make predictions
        predictions = model.predict(images, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)
        
        # Calculate accuracy
        accuracy = np.mean(predicted_labels == true_labels)
        print(f"\n📊 Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Per-class accuracy
        print(f"\n📋 Per-class Results:")
        for i, class_name in enumerate(found_classes):
            class_mask = true_labels == i
            if np.sum(class_mask) > 0:
                class_acc = np.mean(predicted_labels[class_mask] == true_labels[class_mask])
                print(f"  {class_name}: {class_acc:.4f} ({np.sum(class_mask)} samples)")
        
        # Confusion matrix
        try:
            from sklearn.metrics import classification_report, confusion_matrix
            print(f"\n📈 Classification Report:")
            print(classification_report(true_labels, predicted_labels, target_names=found_classes))
            print(f"\n🔢 Confusion Matrix:")
            print(confusion_matrix(true_labels, predicted_labels))
        except ImportError:
            print("\n💡 Install scikit-learn for detailed metrics: pip install scikit-learn")
            
    except Exception as e:
        print(f"❌ TensorFlow evaluation failed: {e}")
        print(f"\n💡 Basic evaluation completed - {len(images)} images loaded successfully")
        print(f"   Classes found: {found_classes}")
        print(f"   To complete evaluation, fix TensorFlow installation or train a new model")

def main():
    """Main evaluation function"""
    if not MODEL_PATH.exists():
        print(f"❌ Model not found at {MODEL_PATH}")
        print(f"   Train a model first using: python scripts/train_minimal.py")
        return
    
    simple_evaluate()

if __name__ == "__main__":
    main()
