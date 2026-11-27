
import io
import json
import numpy as np
import torch

from pathlib import Path
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = Path("waste_classifier.pt")
LABELS_PATH = Path("class_labels.json")

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.40
MAX_FILE_SIZE = 10 * 1024 * 1024

CLASS_NAMES = [
    "Glass",
    "Metal",
    "Organic",
    "Paper",
    "Plastic",
    "Textile"
]

# ==========================================
# VERIFY FILES
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels not found: {LABELS_PATH}")

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    loaded_labels = json.load(f)

if loaded_labels != CLASS_NAMES:
    raise ValueError("Class label order mismatch")

# ==========================================
# LOAD MODEL
# ==========================================

print("[INFO] Loading TorchScript model...")

model = torch.jit.load(
    str(MODEL_PATH),
    map_location="cpu"
)

model.eval()

print("[SUCCESS] Model loaded")
print("[INFO] Classes:", CLASS_NAMES)

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI Waste Classification API",
    description="Six-category AI waste classification",
    version="1.0.0"
)

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def home():
    return {
        "success": True,
        "message": "AI Waste Classification API is running",
        "model": "MobileNetV3Small",
        "categories": CLASS_NAMES
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    # NHWC format, float32, values 0-255.
    # Do NOT divide by 255.

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return torch.from_numpy(image_array)


# ==========================================
# PREDICTION API
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in (
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/jpg",
        "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP image"
        )

    image_bytes = await file.read(MAX_FILE_SIZE + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB"
        )

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    try:
        input_tensor = preprocess_image(image)

        with torch.inference_mode():
            output = model(input_tensor)

        probabilities = (
            output[0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        if probabilities.shape != (6,):
            raise ValueError("Unexpected model output shape")

        if not np.all(np.isfinite(probabilities)):
            raise ValueError("Invalid model output")

        # Preserve existing softmax probabilities.
        # Apply softmax only if output is not a probability vector.

        if (
            np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.isclose(
                probabilities.sum(),
                1.0,
                atol=1e-3
            )
        ):
            shifted = probabilities - np.max(probabilities)
            exp_values = np.exp(shifted)
            probabilities = exp_values / exp_values.sum()

        scores = {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(6)
        }

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        predicted_class, confidence = ranked[0]

        low_confidence = (
            confidence < CONFIDENCE_THRESHOLD
        )

        return {
            "success": True,
            "predicted_class": (
                "Uncertain" if low_confidence
                else predicted_class
            ),
            "confidence": round(
                confidence * 100, 2
            ),
            "low_confidence": low_confidence,
            "top_predictions": [
                {
                    "category": name,
                    "confidence": round(
                        score * 100, 2
                    )
                }
                for name, score in ranked[:3]
            ],
            "all_probabilities": {
                name: round(score * 100, 2)
                for name, score in scores.items()
            }
        }

    except HTTPException:
        raise

    except Exception as error:
        print("[PREDICTION ERROR]", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )
