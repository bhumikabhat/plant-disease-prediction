import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    print("✅ TensorFlow imported successfully")
except ImportError as e:
    print(f"❌ TensorFlow import failed: {e}")
    print("Run: pip uninstall tensorflow keras pandas && pip install tensorflow==2.13.0")
    sys.exit(1)

from scripts.config import PREPARED_ROOT, ARTIFACTS_DIR, MODEL_PATH, LABELS_JSON, IMG_SIZE

def create_simple_model(num_classes):
    """Create a simple CNN model without complex layers"""
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 3)),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation='relu'),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

def main():
    print("🌱 Minimal Plant Disease CNN Trainer")
    print("=" * 50)
    
    # Check if prepared data exists
    if not PREPARED_ROOT.exists():
        print("❌ No prepared data found. Run data_prep.py first!")
        return
    
    # Get class names
    train_dir = PREPARED_ROOT / "train"
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    num_classes = len(class_names)
    
    print(f"Found {num_classes} classes: {class_names}")
    
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Load training data
    train_generator = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )
    
    val_generator = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )
    
    # Create and compile model
    model = create_simple_model(num_classes)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n📊 Model Summary:")
    model.summary()
    
    # Train model
    print("\n🚀 Starting training...")
    history = model.fit(
        train_generator,
        epochs=10,
        validation_data=val_generator,
        verbose=1
    )
    
    # Save model and labels
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    
    with open(LABELS_JSON, 'w') as f:
        json.dump(class_names, f)
    
    print(f"\n✅ Training complete!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Labels saved to: {LABELS_JSON}")
    print(f"Final accuracy: {history.history['accuracy'][-1]:.3f}")

if __name__ == "__main__":
    main()
