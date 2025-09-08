import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path
import json
import argparse

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    print("✅ TensorFlow imported successfully")
except ImportError as e:
    print(f"❌ TensorFlow import failed: {e}")
    print("Run: python scripts/fix_tensorflow.py")
    sys.exit(1)

from scripts.config import PREPARED_ROOT, ARTIFACTS_DIR, MODEL_PATH, LABELS_JSON, IMG_SIZE, BATCH_SIZE, EPOCHS

def create_simple_model(num_classes):
    """Create a simple CNN model that's less likely to have import issues"""
    model = keras.Sequential([
        layers.Rescaling(1./255, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu'),
        layers.MaxPooling2D(),
        
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def main():
    parser = argparse.ArgumentParser(description='Train simple CNN for plant disease detection')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='Batch size')
    args = parser.parse_args()
    
    print("🌱 Simple Plant Disease CNN Training")
    print("=" * 40)
    
    # Check if prepared data exists
    if not PREPARED_ROOT.exists():
        print("❌ Prepared dataset not found!")
        print("Run: python scripts/data_prep.py")
        return
    
    # Create data generators
    train_ds = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "train",
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        label_mode='categorical'
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "val",
        image_size=IMG_SIZE,
        batch_size=args.batch_size,
        label_mode='categorical'
    )
    
    # Get class names and save labels
    class_names = train_ds.class_names
    num_classes = len(class_names)
    
    print(f"📊 Found {num_classes} classes: {class_names}")
    
    # Save labels
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    with open(LABELS_JSON, 'w') as f:
        json.dump(class_names, f)
    print(f"💾 Saved labels to {LABELS_JSON}")
    
    # Create and compile model
    model = create_simple_model(num_classes)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n🏗️  Model Architecture:")
    model.summary()
    
    # Train model
    print(f"\n🚀 Training for {args.epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=1
    )
    
    # Save model
    model.save(MODEL_PATH)
    print(f"💾 Model saved to {MODEL_PATH}")
    
    # Print final results
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"\n✅ Training Complete!")
    print(f"Final Training Accuracy: {final_acc:.3f}")
    print(f"Final Validation Accuracy: {final_val_acc:.3f}")
    
    print(f"\n🎯 Next steps:")
    print(f"1. Evaluate: python scripts/evaluate.py")
    print(f"2. Test prediction: python scripts/predict.py path/to/image.jpg")
    print(f"3. Run GUI: streamlit run streamlit_app.py")

if __name__ == "__main__":
    main()
