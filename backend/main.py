import json
import os
from io import BytesIO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras"))

import numpy as np
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="Plant Disease Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

PLANT_LABELS = {
    "potato": "Potato",
    "bell_pepper": "Bell Pepper",
    "tomato": "Tomato",
}

CROP_KEY = "crop"  # crop detector: says which plant a leaf is, classes are plant keys

LOADED_MODELS = {}
PLANT_CLASSES = {}
CROP_MODEL = None
CROP_CLASSES = []


def format_class_name(raw_name: str) -> str:
    """Convert PlantVillage directory names into clean display labels."""
    cleaned = raw_name
    for prefix in ("Pepper__bell___", "Potato___", "Tomato__Tomato_", "Tomato__"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    if cleaned.startswith("Tomato_"):
        cleaned = cleaned[len("Tomato_"):]
    return " ".join(cleaned.replace("_", " ").split()).title()


def load_all_models() -> None:
    if not os.path.exists(METADATA_PATH):
        raise RuntimeError(
            f"Metadata file not found at {METADATA_PATH}. Run train_models.py first."
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    global CROP_MODEL, CROP_CLASSES
    for key, info in metadata.items():
        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, info["model_file"]))
        if key == CROP_KEY:
            CROP_MODEL, CROP_CLASSES = model, info["class_names"]
        else:
            LOADED_MODELS[key] = model
            PLANT_CLASSES[key] = info["class_names"]


load_all_models()


@app.get("/test")
async def ping():
    return {
        "message": "Plant Disease Classifier API is running!",
        "plants": list(LOADED_MODELS.keys()),
    }


@app.get("/plants")
async def list_plants():
    return {
        plant_key: {
            "label": PLANT_LABELS.get(plant_key, plant_key.title()),
            "classes": [format_class_name(c) for c in classes],
        }
        for plant_key, classes in PLANT_CLASSES.items()
    }


def read_file_as_image(data: bytes) -> np.ndarray:
    try:
        image = Image.open(BytesIO(data)).convert("RGB")
        image = image.resize((256, 256))
        return np.array(image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image reading error: {e}")


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    plant: str = Form("potato"),
):
    plant_key = plant.lower().strip()
    if plant_key not in LOADED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported plant '{plant}'. Choose from: {list(LOADED_MODELS.keys())}",
        )

    try:
        image_data = await file.read()
        image = read_file_as_image(image_data)
        image_batch = np.expand_dims(image, 0)

        # A disease model always picks one of its own classes, even for another crop's
        # leaf, so check the crop first and tell the user if they picked the wrong one.
        if CROP_MODEL is not None:
            crop_pred = CROP_MODEL.predict(image_batch, verbose=0)[0]
            detected = CROP_CLASSES[int(np.argmax(crop_pred))]
            if detected != plant_key:
                return {
                    "mismatch": True,
                    "plant": PLANT_LABELS.get(plant_key, plant_key),
                    "detected_plant": detected,
                    "detected_label": PLANT_LABELS.get(detected, detected),
                    "confidence": float(np.max(crop_pred)),
                }

        prediction = LOADED_MODELS[plant_key].predict(image_batch, verbose=0)
        class_names = PLANT_CLASSES[plant_key]
        idx = int(np.argmax(prediction[0]))
        raw_class = class_names[idx]
        confidence = float(np.max(prediction[0]))

        return {
            "plant": PLANT_LABELS.get(plant_key, plant_key),
            "class": format_class_name(raw_class),
            "raw_class": raw_class,
            "confidence": confidence,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
