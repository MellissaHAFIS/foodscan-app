import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import timm

# ══════════════════════════════════════════════════════════════
#  FOODSCAN — CALORIE ESTIMATOR
#  Model  : tf_efficientnetv2_s.in21k (timm)
#  Input  : 300 × 300 px  │  ImageNet normalisation
#  Output : log1p(kcal) → converted back via expm1 in predict()
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="FoodScan — Calorie Estimator",
    page_icon="🍽️",
    layout="centered",
)

# ── CONFIG ────────────────────────────────────────────────────
IMG_SIZE      = 300                           # must match CFG.img_size in training
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
MODEL_NAME    = "tf_efficientnetv2_s.in21k"
WEIGHTS_PATH  = "best_model.pt"

# ── PAGE HEADER ───────────────────────────────────────────────
st.title("🍽️ FoodScan")
st.subheader("Food Calorie Estimator")
st.write(
    "Upload a photo of a food dish and the model will estimate "
    "its total calorie content in kcal."
)
st.divider()

# ── MODEL DEFINITION ──────────────────────────────────────────
# Copied exactly from the Kaggle v3 notebook Cell 6.
# Architecture must match best_model.pt exactly.

class FoodModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
        in_features = self.model.num_features
        self.regressor = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 1),
        )

    def forward(self, x):
        return self.regressor(self.model(x)).squeeze(-1)  # log1p(calories)


# ── MODEL LOADING ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        st.error(
            f"❌ Weights not found at **{WEIGHTS_PATH}**. "
            "Place `best_model.pt` in the same folder as `app.py`."
        )
        st.stop()

    model = FoodModel()
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# ── PREPROCESSING ─────────────────────────────────────────────
# Matches get_transforms('valid') from the training notebook exactly.
# torchvision is used here — no albumentations needed for inference.

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ── INFERENCE ─────────────────────────────────────────────────
def predict(image: Image.Image, model: nn.Module) -> float:
    tensor = get_transform()(image).unsqueeze(0)   # (1, 3, 300, 300)
    with torch.no_grad():
        log_pred = model(tensor)
    # Model outputs log1p(kcal) — must invert to get real kcal
    return round(torch.expm1(log_pred).clamp(min=0).item(), 1)


# ── CALORIE CONTEXT ───────────────────────────────────────────
def calorie_context(kcal: float) -> tuple[str, str]:
    if kcal < 200:
        return "Light meal",        "🟢"
    elif kcal < 500:
        return "Standard meal",     "🟡"
    elif kcal < 800:
        return "Hearty meal",       "🟠"
    else:
        return "High-calorie meal", "🔴"


# ── MAIN UI ───────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear photo of a single food dish.",
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)

    with col2:
        st.write("")
        st.write("")
        with st.spinner("Estimating calories…"):
            try:
                model      = load_model()
                prediction = predict(image, model)
                label, icon = calorie_context(prediction)

                st.metric(label="Estimated Calories", value=f"{prediction:.0f} kcal")
                st.write(f"{icon} **{label}**")
                st.progress(min(prediction / 1500, 1.0))
                st.caption("Reference scale: 0 – 1 500 kcal")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

else:
    st.info("👆 Upload a food photo above to get a calorie estimate.")

st.divider()
st.caption(
    "FoodScan Challenge — Deep Learning For Images | "
    "M2 IASD Apprenticeship | Université Paris Dauphine - PSL"
)
