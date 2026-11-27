
import os
import json
import spaces

# Import spaces before torch for ZeroGPU compatibility.
import torch
import gradio as gr
import numpy as np

from pathlib import Path
from PIL import Image
from html import escape


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_PATH = Path("waste_classifier.pt")
LABELS_PATH = Path("class_labels.json")

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.40

CLASS_NAMES = [
    "Glass",
    "Metal",
    "Organic",
    "Paper",
    "Plastic",
    "Textile"
]


# =========================================================
# VERIFY FILES
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Missing labels file: {LABELS_PATH}")

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    loaded_labels = json.load(f)

if loaded_labels != CLASS_NAMES:
    raise ValueError(
        f"Class order mismatch. Expected {CLASS_NAMES}, "
        f"received {loaded_labels}"
    )


# =========================================================
# LOAD PYTORCH TORCHSCRIPT MODEL
# =========================================================

print("[INFO] Loading PyTorch TorchScript model...")

model = torch.jit.load(
    str(MODEL_PATH),
    map_location="cpu"
)

model.eval()

print("[INFO] PyTorch model loaded successfully.")


# =========================================================
# REGISTER MODEL WITH ZEROGPU
# =========================================================

print("[INFO] Registering model with ZeroGPU...")

# Keep model on CUDA through ZeroGPU's device handling.
model.to("cuda")
model.eval()

print("[SUCCESS] Model registered with ZeroGPU.")
print("[INFO] Classes:", CLASS_NAMES)


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    # IMPORTANT:
    # The converted model expects NHWC:
    # (batch, height, width, channels)
    #
    # Keep values between 0 and 255.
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


# =========================================================
# ZEROGPU PREDICTION
# =========================================================

@spaces.GPU(duration=30)
def analyze_image(image):

    if image is None:
        return (
            {},
            "<p>Please upload an image first.</p>",
            {}
        )

    try:

        input_tensor = preprocess_image(image)

        input_tensor = input_tensor.to("cuda")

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
            raise ValueError(
                f"Unexpected model output shape: {probabilities.shape}"
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                "Model returned invalid probabilities."
            )

        scores = {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(len(CLASS_NAMES))
        }

        sorted_scores = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        predicted_class, confidence = sorted_scores[0]

        confidence_percent = confidence * 100

        if confidence < CONFIDENCE_THRESHOLD:

            heading = "Low Confidence"
            display_class = "Uncertain"

            message = (
                "The image is difficult to classify confidently. "
                "Try a clearer image showing the waste item."
            )

        else:

            heading = "Classification Result"
            display_class = predicted_class

            message = (
                f"The AI model classified this image as "
                f"{escape(predicted_class)}."
            )

        # Top three predictions.
        top_html = ""

        for name, score in sorted_scores[:3]:

            percentage = score * 100

            top_html += f"""
            <div class="score-row">
                <span>{escape(name)}</span>
                <strong>{percentage:.2f}%</strong>
            </div>
            """

        result_html = f"""
        <div class="result-card">

            <div class="result-heading">
                {heading}
            </div>

            <div class="predicted-class">
                {escape(display_class)}
            </div>

            <div class="confidence">
                Confidence: {confidence_percent:.2f}%
            </div>

            <p class="message">
                {message}
            </p>

            <hr>

            <div class="result-heading">
                Top Predictions
            </div>

            {top_html}

            <p class="disclaimer">
                This is an AI-generated image classification.
                It does not determine recyclability or local
                waste-disposal rules.
            </p>

        </div>
        """

        print(
            f"[PREDICTION] {predicted_class}: "
            f"{confidence_percent:.2f}%"
        )

        return scores, result_html, scores

    except Exception as error:

        print("[PREDICTION ERROR]", repr(error))

        return (
            {},
            f"<div class='result-card'>"
            f"<b>Prediction failed</b>"
            f"<p>{escape(str(error))}</p>"
            f"</div>",
            {}
        )


# =========================================================
# INTERFACE DESIGN
# =========================================================

CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}

.main-title {
    text-align: center;
    padding: 22px 10px;
}

.result-card {
    padding: 24px;
    border-radius: 18px;
    border: 1px solid var(--border-color-primary);
    background: var(--block-background-fill);
}

.result-heading {
    font-size: 14px;
    color: var(--body-text-color-subdued);
    margin-bottom: 10px;
}

.predicted-class {
    font-size: 32px;
    font-weight: 800;
    margin: 10px 0;
}

.confidence {
    font-size: 17px;
    font-weight: 600;
}

.message {
    line-height: 1.6;
    margin: 15px 0;
}

.score-row {
    display: flex;
    justify-content: space-between;
    padding: 11px 0;
    border-bottom: 1px solid var(--border-color-primary);
}

.disclaimer {
    font-size: 12px;
    color: var(--body-text-color-subdued);
    margin-top: 20px;
    line-height: 1.5;
}
"""


# =========================================================
# GRADIO APP
# =========================================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    css=CSS,
    title="AI Waste Classification"
) as demo:

    gr.Markdown(
        """
        # ♻️ AI Waste Classification

        ### Smart image-based waste classification

        Upload an image or capture one using your camera
        to identify its waste category.
        """,
        elem_classes=["main-title"]
    )

    with gr.Row():

        with gr.Column():

            image_input = gr.Image(
                label="Upload or Capture Waste Image",
                type="pil",
                sources=["upload", "webcam"],
                height=380
            )

            with gr.Row():

                analyze_button = gr.Button(
                    "Analyze Waste",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear",
                    variant="secondary"
                )

        with gr.Column():

            prediction_output = gr.Label(
                label="Class Probabilities",
                num_top_classes=3
            )

            result_output = gr.HTML()

            probability_output = gr.JSON(
                label="Detailed Probabilities"
            )

    analyze_button.click(
        fn=analyze_image,
        inputs=image_input,
        outputs=[
            prediction_output,
            result_output,
            probability_output
        ],
        concurrency_limit=1
    )

    clear_button.click(
        fn=lambda: (None, {}, "", {}),
        inputs=None,
        outputs=[
            image_input,
            prediction_output,
            result_output,
            probability_output
        ],
        queue=False
    )

    gr.Markdown(
        """
        ---

        **Model:** MobileNetV3Small (PyTorch)

        **Image Input:** 224 × 224 RGB

        **Categories:** Glass · Metal · Organic · Paper · Plastic · Textile

        **Inference:** Hugging Face ZeroGPU
        """
    )


# =========================================================
# START APPLICATION
# =========================================================

demo.queue(default_concurrency_limit=1).launch()
