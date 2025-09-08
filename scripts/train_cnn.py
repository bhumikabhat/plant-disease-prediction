import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from scripts.config import PREPARED_ROOT, ARTIFACTS_DIR, MODEL_PATH, LABELS_JSON, NORMALIZATION_JSON, IMG_SIZE, CHANNELS, SEED
from scripts.build_model import build_cnn
from scripts.utils_images import load_json

def load_dataset(prepared_root: Path, batch_size: int = 32, img_size=(224,224)):
    train_ds = keras.utils.image_dataset_from_directory(
        prepared_root / "train",
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True,
        seed=SEED,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        prepared_root / "val",
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False,
        seed=SEED,
    )
    class_names = train_ds.class_names
    return train_ds, val_ds, class_names

def add_normalization(ds, norm_stats):
    mean = tf.constant(norm_stats["mean"], dtype=tf.float32)
    std = tf.constant(norm_stats["std"], dtype=tf.float32)
    def normalize(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = (image - mean) / std
        return image, label
    return ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE)

def main(epochs: int, batch_size: int):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    norm_stats = load_json(NORMALIZATION_JSON)

    train_ds, val_ds, class_names = load_dataset(PREPARED_ROOT, batch_size=batch_size, img_size=IMG_SIZE)
    train_ds = add_normalization(train_ds, norm_stats).prefetch(tf.data.AUTOTUNE)
    val_ds = add_normalization(val_ds, norm_stats).prefetch(tf.data.AUTOTUNE)

    model = build_cnn(input_shape=(IMG_SIZE[0], IMG_SIZE[1], CHANNELS), num_classes=len(class_names))
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(filepath=str(MODEL_PATH), save_best_only=True, monitor="val_accuracy", mode="max"),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save labels
    with open(LABELS_JSON, "w") as f:
        json.dump({"class_names": class_names}, f, indent=2)

    print(f"Best model saved to {MODEL_PATH.resolve()}")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN on prepared PlantVillage subset.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    main(args.epochs, args.batch_size)
