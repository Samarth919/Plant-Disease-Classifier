"""Train one disease CNN per crop, plus a crop detector, and write
models/*.keras + models/metadata.json.

Runs Keras on the PyTorch backend so training uses the NVIDIA GPU on Windows
(TensorFlow has no native-Windows GPU support after 2.10). The saved .keras
files are backend-independent, so the FastAPI backend still loads them with TensorFlow.

Usage:  python train_models.py              # everything
        python train_models.py tomato       # one disease model
        python train_models.py crop         # crop detector only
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
# Crop detector: trained on all of PlantVillage/ (one class per crop folder, disease
# subfolders included). Smaller images are enough to tell crops apart, and train faster.
CROP_KEY = "crop"
CROP_IMAGE_SIZE = 128
ALL_MODELS = list(PLANTS) + [CROP_KEY]


def load_splits(dataset_dir, image_size):
    """80/10/10 split done once on file paths, so test images are never trained on."""
    train_ds, holdout_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=0.2,
        subset="both",
        seed=SEED,
        image_size=(image_size, image_size),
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
    counts = np.array([sum(len(files) for _, _, files in os.walk(os.path.join(dataset_dir, c)))
                       for c in class_names])
    weights = counts.sum() / (len(counts) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def build_cnn(num_classes, image_size):
    model = keras.Sequential([
        # Any input size: the backend always sends 256x256, Resizing scales it to image_size.
        keras.Input(shape=(None, None, CHANNELS)),
        layers.Resizing(image_size, image_size),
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
        # The 6th block needs >=256 px input; at 128 px the feature map is already 2x2 here.
        *([layers.Conv2D(64, (3, 3), activation="relu"), layers.MaxPooling2D((2, 2))]
          if image_size >= 256 else []),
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


def train_model(key):
    is_crop = key == CROP_KEY
    dataset_dir = DATASETS_DIR if is_crop else os.path.join(DATASETS_DIR, PLANTS[key])
    image_size = CROP_IMAGE_SIZE if is_crop else IMAGE_SIZE
    print(f"\n=== Training {key} from {dataset_dir} ===")
    keras.utils.set_random_seed(SEED)
    train_ds, val_ds, test_ds, class_names = load_splits(dataset_dir, image_size)
    print(f"Classes ({len(class_names)}): {class_names}")

    model = build_cnn(len(class_names), image_size)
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
    model_file = f"{key}_model.keras"
    model.save(os.path.join(MODELS_DIR, model_file))
    print(f"{key}: test_acc={test_acc:.4f}  per-class={per_class}")

    if is_crop:  # store crop classes as plant keys ("Pepper_Bell" -> "bell_pepper")
        folder_to_key = {folder: k for k, folder in PLANTS.items()}
        class_names = [folder_to_key[c] for c in class_names]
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

    selected = sys.argv[1:] or ALL_MODELS
    os.makedirs(MODELS_DIR, exist_ok=True)
    metadata = {}
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)

    for key in selected:
        metadata[key] = train_model(key)
        with open(METADATA_PATH, "w", encoding="utf-8") as f:  # save after each model
            json.dump({k: metadata[k] for k in ALL_MODELS if k in metadata}, f, indent=2)
    print(f"\nWrote metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
