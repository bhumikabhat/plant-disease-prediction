import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

from scripts.config import PREPARED_ROOT, MODEL_PATH, LABELS_JSON, NORMALIZATION_JSON, IMG_SIZE, SEED
from scripts.train_cnn import add_normalization
from scripts.train_minimal import add_normalization
from scripts.utils_images import load_json

def main():
    with open(LABELS_JSON, "r") as f:
        labels_obj = json.load(f)
    class_names = labels_obj["class_names"]
    norm_stats = load_json(NORMALIZATION_JSON)

    test_ds = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "test",
        labels="inferred",
        label_mode="int",
        batch_size=32,
        image_size=IMG_SIZE,
        shuffle=False,
        seed=SEED,
    )
    test_ds = add_normalization(test_ds, norm_stats)

    model = keras.models.load_model(str(MODEL_PATH))
    loss, acc = model.evaluate(test_ds, verbose=1)
    print(f"Test accuracy: {acc:.4f} | loss: {loss:.4f}")

    # Confusion matrix
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    try:
        from sklearn.metrics import classification_report, confusion_matrix
        print(classification_report(y_true, y_pred, target_names=class_names))
        print(confusion_matrix(y_true, y_pred))
    except Exception as e:
        print("Install scikit-learn to see detailed metrics:", e)

if __name__ == "__main__":
    main()
