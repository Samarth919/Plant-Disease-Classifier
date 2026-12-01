"""Train one CNN per crop and write models/*.keras + models/metadata.json.

Runs Keras on the PyTorch backend so training uses the NVIDIA GPU on Windows
(TensorFlow has no native-Windows GPU support after 2.10). The saved .keras
files are backend-independent, so the FastAPI backend still loads them with TensorFlow.

Usage:  python train_models.py              # all crops
        python train_models.py tomato       # one crop
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
from keras import layers

IMAGE_SIZE = 256
BATCH_SIZE = 32
CHANNELS = 3
MAX_EPOCHS = 30
SEED = 42

DATASETS_DIR = os.path.join(os.path.dirname(BASE_DIR), "Datasets", "PlantVillage")
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

PLANTS = {
    "potato": "Potato",
    "bell_pepper": "Pepper_Bell",
    "tomato": "Tomato",
}


def load_splits(dataset_dir):
    """80/10/10 split done once on file paths, so test images are never trained on."""
    train_ds, holdout_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="both",
        seed=SEED,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
    )
    # holdout_ds is not reshuffled between iterations, so take/skip is a stable split.
    half = len(holdout_ds) // 2
    val_ds, test_ds = holdout_ds.take(half), holdout_ds.skip(half)
    class_names = list(train_ds.class_names)
    # No .cache(): tomato (16k images) does not fit in 16 GB RAM as float32.
    autotune = -1  # tf.data.AUTOTUNE
    return (train_ds.prefetch(autotune), val_ds.prefetch(autotune),
            test_ds.prefetch(autotune), class_names)


def class_weights(dataset_dir, class_names):
    """Balance rare classes (e.g. Potato___healthy has 152 images vs 1000)."""
    counts = np.array([len(os.listdir(os.path.join(dataset_dir, c))) for c in class_names])
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def build_cnn(num_classes):
    model = keras.Sequential([
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),
        layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def per_class_accuracy(model, test_ds, class_names):
    y_true, y_pred = [], []
    for images, labels in test_ds:
        y_true.append(np.asarray(labels))
        y_pred.append(np.argmax(model.predict(images, verbose=0), axis=1))
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    return {
        name: round(float(np.mean(y_pred[y_true == i] == i)), 4)
        for i, name in enumerate(class_names) if np.any(y_true == i)
    }


def train_plant(plant_key, folder):
    dataset_dir = os.path.join(DATASETS_DIR, folder)
    print(f"\n=== Training {plant_key} from {dataset_dir} ===")
    keras.utils.set_random_seed(SEED)
    train_ds, val_ds, test_ds, class_names = load_splits(dataset_dir)
    print(f"Classes ({len(class_names)}): {class_names}")

    model = build_cnn(len(class_names))
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        class_weight=class_weights(dataset_dir, class_names),
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True),
        ],
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    per_class = per_class_accuracy(model, test_ds, class_names)
    model_file = f"{plant_key}_model.keras"
    model.save(os.path.join(MODELS_DIR, model_file))
    print(f"{plant_key}: test_acc={test_acc:.4f}  per-class={per_class}")

    return {
        "model_file": model_file,
        "class_names": class_names,
        "test_accuracy": round(float(test_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "per_class_test_accuracy": per_class,
    }


def main():
    import torch
    print("Keras backend:", keras.backend.backend(),
          "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (CPU)")

    selected = sys.argv[1:] or list(PLANTS)
    os.makedirs(MODELS_DIR, exist_ok=True)
    metadata = {}
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)

    for plant_key in selected:
        metadata[plant_key] = train_plant(plant_key, PLANTS[plant_key])
        with open(METADATA_PATH, "w", encoding="utf-8") as f:  # save after each crop
            json.dump({k: metadata[k] for k in PLANTS if k in metadata}, f, indent=2)
    print(f"\nWrote metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
