import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import os
import timm

st.set_page_config(
    page_title="FoodScan — Calorie Estimator",
    page_icon="🍽️",
    layout="centered",
)

# ── CONFIG ────────────────────────────────────────────────────
IMG_SIZE      = 300
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
MODEL_NAME    = "tf_efficientnetv2_s.in21k"
WEIGHTS_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pt")

# ── MOBILE-FRIENDLY CSS ───────────────────────────────────────
# Increases tap-target sizes and tightens spacing on small screens.
st.markdown("""
<style>
    /* larger tab labels on mobile */
    .stTabs [data-baseweb="tab"] { font-size: 1.05rem; padding: 0.6rem 1.2rem; }
    /* metric value bigger */
    [data-testid="stMetricValue"] { font-size: 2.4rem !important; }
    /* reduce top padding */
    .block-container { padding-top: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────
st.title("🍽️ FoodScan")
st.caption("Point your camera at a dish — get an instant calorie estimate.")
st.divider()

# ── MODEL ─────────────────────────────────────────────────────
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
        return self.regressor(self.model(x)).squeeze(-1)


@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        st.error(f"❌ Weights not found: `{WEIGHTS_PATH}`")
        st.stop()
    model = FoodModel()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model


# ── INFERENCE ─────────────────────────────────────────────────
def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def predict(image: Image.Image, model: nn.Module) -> float:
    tensor = get_transform()(image).unsqueeze(0)
    with torch.no_grad():
        log_pred = model(tensor)
    return round(torch.expm1(log_pred).clamp(min=0).item(), 1)

def calorie_context(kcal: float) -> tuple[str, str]:
    if kcal < 200:   return "Light meal",        "🟢"
    elif kcal < 500: return "Standard meal",      "🟡"
    elif kcal < 800: return "Hearty meal",        "🟠"
    else:            return "High-calorie meal",  "🔴"

def show_result(image: Image.Image):
    """Run inference and display results for any image source."""
    st.image(image, use_container_width=True)
    with st.spinner("Estimating calories…"):
        try:
            model       = load_model()
            prediction  = predict(image, model)
            label, icon = calorie_context(prediction)

            st.metric(label="Estimated Calories", value=f"{prediction:.0f} kcal")
            st.write(f"{icon} **{label}**")
            st.progress(min(prediction / 1500, 1.0))
            st.caption("Reference scale: 0 – 1,500 kcal")
        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ── TWO INPUT MODES (tabs) ────────────────────────────────────
tab_camera, tab_upload = st.tabs(["📷  Camera", "📁  Upload"])

# ── TAB 1: CAMERA (primary on mobile) ────────────────────────
with tab_camera:
    st.write("Tap the button below to open your camera.")

    # st.camera_input() triggers the Android/iOS native camera.
    # On desktop it opens the webcam.
    camera_photo = st.camera_input(
        label="Take a photo of your dish",
        help="On Android: tap → allow camera access → snap the photo.",
    )

    if camera_photo is not None:
        image = Image.open(camera_photo).convert("RGB")
        st.divider()
        show_result(image)

# ── TAB 2: UPLOAD (from gallery or file manager) ─────────────
with tab_upload:
    st.write("Upload an existing photo from your gallery.")

    uploaded_file = st.file_uploader(
        label="Choose a food image",
        type=["jpg", "jpeg", "png"],
        help="Tap to open your file manager or gallery.",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.divider()
        show_result(image)

    elif camera_photo is None:
        st.info("👆 Select a photo to get a calorie estimate.")

# ── FOOTER ────────────────────────────────────────────────────
st.divider()
st.caption(
    "FoodScan Challenge — Deep Learning For Images | "
    "M2 IASD Apprenticeship | Université Paris Dauphine - PSL"
)