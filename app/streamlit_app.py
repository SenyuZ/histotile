"""Interactive demo: drop an H&E tile → tissue class + Grad-CAM + live Macenko toggle.

Run locally::

    streamlit run app/streamlit_app.py

The single most clickable artifact in the repo: a reviewer can upload a tile (or pick
an example), see the predicted tissue class with probabilities, see *where* the model
looked (Grad-CAM), and toggle **Macenko normalisation** on/off to watch the input —
and the prediction — change. Mirrors the caching pattern of the GraFT Streamlit GUI.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `histotile` importable on Streamlit Community Cloud, where the package is not
# pip-installed — the source lives under src/ and the cloud runs this file directly.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from histotile.data.datasets import (  # noqa: E402
    NCT_CRC_CLASS_DESCRIPTIONS,
    build_transforms,
)
from histotile.engine import load_checkpoint  # noqa: E402
from histotile.explain.gradcam import compute_cam, overlay_cam  # noqa: E402
from histotile.models.cnn import build_model  # noqa: E402
from histotile.preprocess.stain import MacenkoStainNormalizer  # noqa: E402
from histotile.utils import get_device  # noqa: E402

# Prefer the small model committed for the hosted demo; fall back to a local run.
DEFAULT_MODEL = REPO / "app/model/resnet18_macenko.pth"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = REPO / "artifacts/resnet18_macenko/model.pth"
REF_TILE = REPO / "assets/reference_tile.png"
EXAMPLES = REPO / "assets/examples"

st.set_page_config(page_title="histotile — H&E tile classifier", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def load_model(model_path: str):
    device = get_device("auto")
    bundle = load_checkpoint(model_path, map_location=device)
    model, _ = build_model(bundle["backbone"], len(bundle["class_names"]), pretrained=False)
    model.load_state_dict(bundle["model_state_dict"])
    model.to(device).eval()
    return model, bundle, device


@st.cache_resource(show_spinner="Fitting Macenko reference…")
def macenko_normalizer():
    return MacenkoStainNormalizer().fit(Image.open(REF_TILE).convert("RGB"))


@torch.no_grad()
def predict(model, bundle, device, img: Image.Image) -> np.ndarray:
    tfm = build_transforms(bundle["img_size"], train=False)
    x = tfm(img).unsqueeze(0).to(device)
    return model(x).softmax(1).cpu().numpy()[0]


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🔬 histotile")
st.sidebar.caption("9-class colorectal H&E tile classifier (NCT-CRC) + Grad-CAM")
model_path = st.sidebar.text_input("Model checkpoint", str(DEFAULT_MODEL))
apply_macenko = st.sidebar.checkbox(
    "Apply Macenko normalisation", value=False,
    help="Normalise the input tile's stain onto a reference before classifying.",
)
st.sidebar.markdown("---")
source = st.sidebar.radio("Tile source", ["Example", "Upload"], horizontal=True)

if not Path(model_path).exists():
    st.title("histotile — H&E tile classifier")
    st.warning(
        f"No model checkpoint at `{model_path}`. Train one first "
        "(`python scripts/run_stain_experiment.py --data-dir data`) or point to an "
        "existing `model.pth`."
    )
    st.stop()

model, bundle, device = load_model(model_path)
class_names = bundle["class_names"]

# ---------------------------------------------------------------- input tile
img = None
if source == "Upload":
    up = st.sidebar.file_uploader("H&E tile (PNG/TIFF/JPG)", type=["png", "tif", "tiff", "jpg", "jpeg"])
    if up is not None:
        img = Image.open(up).convert("RGB")
else:
    examples = sorted(EXAMPLES.glob("*.png"))
    names = [p.stem for p in examples]
    pick = st.sidebar.selectbox("Example tile (true class)", names)
    img = Image.open(EXAMPLES / f"{pick}.png").convert("RGB")

st.title("histotile — what tissue is this, and where is the model looking?")

if img is None:
    st.info("Upload a tile or choose an example from the sidebar.")
    st.stop()

# Optional live stain normalisation.
shown_input = img
if apply_macenko:
    shown_input = macenko_normalizer()(img)

probs = predict(model, bundle, device, shown_input)
top = int(probs.argmax())

# ---------------------------------------------------------------- layout
col_in, col_cam, col_pred = st.columns([1.1, 1.1, 1.4])

with col_in:
    st.subheader("Input")
    if apply_macenko:
        st.image(img, caption="raw", use_container_width=True)
        st.image(shown_input, caption="Macenko-normalised", use_container_width=True)
    else:
        st.image(shown_input, caption="tile", use_container_width=True)

with col_cam:
    st.subheader("Grad-CAM")
    cam, idx, _ = compute_cam(model, bundle, shown_input, device)
    st.image(overlay_cam(shown_input, cam, bundle["img_size"]), use_container_width=True)
    st.caption("Warm = regions driving the prediction.")

with col_pred:
    st.subheader("Prediction")
    st.metric(class_names[top], f"{probs[top] * 100:.1f}%",
              help=NCT_CRC_CLASS_DESCRIPTIONS.get(class_names[top], ""))
    order = np.argsort(probs)[::-1]
    st.bar_chart({"probability": {class_names[i]: float(probs[i]) for i in order}})
    st.caption(NCT_CRC_CLASS_DESCRIPTIONS.get(class_names[top], ""))

st.markdown("---")
st.caption(
    "Model: %s (%s). Headline metric is balanced accuracy; the trivially-separable "
    "`BACK` class inflates plain accuracy. Toggle Macenko in the sidebar to see stain "
    "normalisation change the input and the prediction." % (bundle.get("run_name", "?"),
                                                            bundle["backbone"])
)
