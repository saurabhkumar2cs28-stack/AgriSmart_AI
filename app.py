import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="AgriSmart AI | Crop Disease Detection",
    page_icon="🌱",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def display_name(raw_name: str) -> str:
    crop, _, disease = raw_name.partition("___")
    crop = crop.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip()
    return f"{crop.title()} — {disease.title()}"


# General, low-risk first steps. Confirm diagnosis locally before chemical treatment.
RECOMMENDATIONS = {
    "healthy": [
        "Plant appears healthy according to this model.",
        "Continue regular field scouting and maintain balanced irrigation and nutrition.",
    ],
    "Cercospora_leaf_spot Gray_leaf_spot": [
        "Remove heavily affected residue where practical and rotate crops.",
        "Improve airflow and avoid prolonged leaf wetness.",
        "Ask your local agricultural extension/KVK about locally registered disease management options.",
    ],
    "Common_rust": [
        "Scout nearby plants for rust pustules and monitor spread.",
        "Avoid unnecessary overhead irrigation; use locally recommended resistant varieties where available.",
        "Seek local agricultural advice if symptoms are spreading rapidly.",
    ],
    "Northern_Leaf_Blight": [
        "Remove or manage infected crop residue where practical and rotate crops.",
        "Monitor lower leaves and nearby plants for expanding lesions.",
        "Ask a local agronomist/KVK about locally suitable management options.",
    ],
    "Early_blight": [
        "Remove badly affected lower leaves and dispose of them away from the crop.",
        "Water near the soil rather than wetting foliage; maintain spacing and airflow.",
        "Use crop rotation and mulch to reduce soil splash.",
    ],
    "Late_blight": [
        "Treat this as potentially urgent: isolate affected plant material and avoid handling healthy plants after diseased plants.",
        "Avoid overhead irrigation and do not compost heavily infected material.",
        "Contact a local agricultural officer/KVK promptly for confirmation and locally registered control measures.",
    ],
    "Bacterial_spot": [
        "Avoid working among wet plants and reduce leaf wetness.",
        "Remove severely affected leaves and sanitize tools between plants.",
        "Use disease-free seed/seedlings and seek local advice before applying any bactericide.",
    ],
    "Leaf_Mold": [
        "Increase spacing and ventilation; reduce humidity and prolonged leaf wetness.",
        "Remove badly affected leaves and avoid overhead watering.",
        "For greenhouse crops, improve air circulation and monitor humidity.",
    ],
    "Septoria_leaf_spot": [
        "Remove infected lower leaves and keep them out of the field.",
        "Use mulch and soil-level watering to reduce splash onto leaves.",
        "Rotate crops and clean up plant debris after harvest.",
    ],
    "Spider_mites Two-spotted_spider_mite": [
        "Inspect leaf undersides for mites and fine webbing before taking action.",
        "Avoid excessive dust and water-stressed plants; conserve beneficial insects.",
        "Ask local agricultural extension staff about integrated mite management options.",
    ],
    "Target_Spot": [
        "Remove heavily affected leaves and improve plant spacing and airflow.",
        "Avoid overhead irrigation and reduce prolonged leaf wetness.",
        "Confirm the diagnosis locally before choosing a treatment.",
    ],
    "Tomato_Yellow_Leaf_Curl_Virus": [
        "Inspect plants for whiteflies, which can spread this virus.",
        "Remove and safely dispose of confirmed infected plants where advised locally.",
        "Use clean seedlings and seek local advice on integrated whitefly management.",
    ],
    "Tomato_mosaic_virus": [
        "Disinfect tools and wash hands after handling affected plants.",
        "Remove confirmed infected plants where advised; do not use them for propagation.",
        "Use certified disease-free seed and avoid tobacco contamination when handling plants.",
    ],
}


def recommendations_for(raw_label: str):
    if "healthy" in raw_label.lower():
        return RECOMMENDATIONS["healthy"]
    for key, advice in RECOMMENDATIONS.items():
        if key != "healthy" and key in raw_label:
            return advice
    return [
        "Recheck the leaf and compare symptoms with a trusted local crop-disease guide.",
        "Consult your local KVK/agricultural extension officer before applying pesticides.",
    ]


st.title("🌱 AgriSmart AI")
st.subheader("AI-Powered Crop Disease Detection")
st.caption("CNN-based image classification for corn (maize), potato and tomato leaves.")

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error("Required files are missing. Keep model.keras and class_names.json beside app.py.")
    st.stop()

try:
    model = load_model()
    class_names = load_classes()
except Exception as exc:
    st.error(f"Could not load the model or class labels: {exc}")
    st.stop()

with st.sidebar:
    st.header("Model information")
    st.write("**Architecture:** CNN (Keras)")
    st.write("**Input size:** 256 × 256 RGB")
    st.write("**Classes:** 17")
    st.write("**Supported crops:** Corn, potato, tomato")
    st.info(
        "This app uses a third-party pretrained model. Predictions are screening assistance, "
        "not a confirmed diagnosis. Verify important decisions with an agricultural expert."
    )

uploaded = st.file_uploader(
    "Upload a clear crop-leaf image",
    type=["jpg", "jpeg", "png"],
    help="Use a well-lit, focused image with one leaf filling most of the frame.",
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded leaf image", width=360)

        if st.button("🔍 Detect crop disease", type="primary", width="stretch"):
            with st.spinner("Analysing image with the CNN model..."):
                resized = image.resize((256, 256), Image.Resampling.BILINEAR)
                array = np.asarray(resized, dtype=np.float32) / 255.0
                batch = np.expand_dims(array, axis=0)

                raw_predictions = np.asarray(model.predict(batch, verbose=0))[0].astype(float)

                # The published model's reference app uses resize-to-256 and divide-by-255.
                # Normalize only if outputs are not already probability-like.
                if (
                    np.any(raw_predictions < 0)
                    or np.any(raw_predictions > 1)
                    or not np.isclose(np.sum(raw_predictions), 1.0, atol=0.02)
                ):
                    shifted = raw_predictions - np.max(raw_predictions)
                    exp_values = np.exp(shifted)
                    probabilities = exp_values / np.sum(exp_values)
                else:
                    probabilities = raw_predictions

                best_index = int(np.argmax(probabilities))
                best_label = class_names[best_index]
                confidence = float(probabilities[best_index]) * 100.0

            st.divider()
            st.subheader("🎯 Prediction result")
            st.markdown(f"### {display_name(best_label)}")
            st.metric("Model confidence", f"{confidence:.1f}%")
            st.progress(min(max(confidence / 100.0, 0.0), 1.0))

            if confidence < 60:
                st.warning(
                    "Confidence is low. Try a sharper, well-lit photo with the leaf filling "
                    "most of the frame. Do not rely on this result alone."
                )
            elif confidence < 80:
                st.info("Moderate confidence. Verify the symptoms before acting.")
            else:
                st.success("The model has a strong preference for this class; this is not proof of diagnosis.")

            st.markdown("#### 🌿 Suggested next steps")
            for item in recommendations_for(best_label):
                st.write(f"• {item}")

            st.markdown("#### Top 3 model predictions")
            top_indices = np.argsort(probabilities)[::-1][:3]
            for rank, index in enumerate(top_indices, start=1):
                score = float(probabilities[index]) * 100.0
                st.write(f"{rank}. {display_name(class_names[int(index)])} — {score:.1f}%")
                st.progress(min(max(score / 100.0, 0.0), 1.0))

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")

st.divider()
st.caption(
    "Academic prototype. The pretrained model is not independently validated by this app "
    "on local farm images. Do not apply pesticides solely from an AI prediction."
)
