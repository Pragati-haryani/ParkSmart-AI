# ============================================================
# PARKSMART AI - FINAL STREAMLIT DASHBOARD
# ============================================================

# 1. Import libraries
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

from parking_detection import analyze_parking, classify_crop

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="ParkSmart AI", page_icon="🚗", layout="wide")

# 2. Dashboard styling
st.markdown("""
<style>
.stApp {background:#f2f6fa}
.block-container {max-width:1400px; padding-top:2rem}
[data-testid="stSidebar"] {background:#e5edf5}
.ps-header {background:linear-gradient(110deg,#132c45,#087e82);
color:#fff; border-radius:16px; padding:24px 28px; margin-bottom:18px}
.ps-title {font-size:2.25rem; font-weight:800; line-height:1.2}
.ps-sub {color:#ddf4f4; margin-top:7px}
[data-testid="stMetric"] {background:white;border:1px solid #dce5ed;
padding:14px;border-radius:12px}
[data-testid="stImage"] img {border-radius:11px}
</style>
<div class="ps-header"><div class="ps-title">🚗 ParkSmart AI</div>
<div class="ps-sub">AI-Based Smart Parking Availability Detection System</div></div>
""", unsafe_allow_html=True)

# 3. Load the pretrained parking space detector only once.
@st.cache_resource
def load_detector():
    local = BASE / "parking_lot.pt"
    if not local.exists():
        downloaded = hf_hub_download(
            repo_id="simahanyan/parking-lot-yolo26m",
            filename="weights/parking_lot.pt"
        )
        return YOLO(downloaded)
    return YOLO(str(local))


# 4. Load our original CNN only when the CNN demonstration is used.
@st.cache_resource
def load_cnn():
    import tensorflow as tf
    return tf.keras.models.load_model(BASE / "parksmart_model.keras", compile=False)


def png_bytes(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


# 5. Select the parking image
st.sidebar.title("ParkSmart AI")
page = st.sidebar.radio("Section", ["Parking analysis", "Custom CNN evaluation"])
if page == "Parking analysis":
    source = st.sidebar.radio("Image source", ["Upload image", "Sample images"])
    high_detail = st.sidebar.checkbox("High-detail detection", value=True,
        help="Analyzes the full image and overlapping tiles. More processing time.")
    image = None
    name = ""
    if source == "Upload image":
        upload = st.sidebar.file_uploader("Choose parking photo", type=["jpg","jpeg","png","webp"])
        if upload:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
                name = upload.name
            except Exception:
                st.error("Could not open the selected image.")
    else:
        samples = sorted(p for p in (BASE/"sample_images").glob("*")
                         if p.suffix.lower() in [".jpg",".jpeg",".png",".webp"])
        if samples:
            selected = st.sidebar.selectbox("Select sample", samples, format_func=lambda p:p.name)
            image = ImageOps.exif_transpose(Image.open(selected)).convert("RGB")
            name = selected.name
        else:
            st.sidebar.info("Add photos to the sample_images folder, or upload an image.")

    st.sidebar.caption("Green = predicted available · Red = predicted occupied · Yellow = possible slot, unverified.")
    if image is None:
        st.info("Choose a parking photograph to begin. Clear overhead or elevated parking images work best.")
        st.stop()

    # 6. Run detection on the selected image
    import hashlib
    key = (hashlib.sha256(image.tobytes()).hexdigest(), image.size, high_detail)
    st.caption(name)
    if st.button("Analyze parking availability", type="primary"):
        try:
            with st.spinner("Detecting parking spaces..."):
                result = analyze_parking(image, load_detector(), high_detail)
            st.session_state["analysis"] = (key, result)
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")

    cached = st.session_state.get("analysis")
    if not cached or cached[0] != key:
        st.image(image, caption="Original parking image", width=900)
        st.stop()

    # 7. Display the results and parking statistics.
    report = cached[1]
    st.subheader("Parking overview")
    columns = st.columns(5)
    columns[0].metric("Detected spaces", report["detected"])
    columns[1].metric("Available", report["available"])
    columns[2].metric("Occupied", report["occupied"])
    columns[3].metric("Uncertain candidates", report["uncertain"])
    percentage = report["availability"]
    columns[4].metric("Availability", f"{percentage:.1f}%" if percentage is not None else "—")
    st.caption("Availability = predicted available ÷ YOLO-detected spaces. Yellow candidates are excluded.")
    if not report["detected"]:
        st.warning("No parking spaces detected. Try a clearer parking image.")
    left, right = st.columns(2)
    left.image(image, caption="Original parking image", use_container_width=True)
    right.image(report["image"], caption="Automatic parking detection result", use_container_width=True)
    st.markdown("🟢 Available &nbsp;&nbsp; 🔴 Occupied &nbsp;&nbsp; 🟡 Possible space — needs verification")
    if report["uncertain"]:
        st.warning("Yellow boxes are potential parking spaces inferred from row spacing. They are not verified parking spots.")

    st.download_button("Download detection result", png_bytes(report["image"]),
                       "parking_result.png", "image/png")
    with st.expander("View individual parking space predictions"):
        rows = [{"Slot": s["slot"], "Status": s["status"], "Source": s["source"],
                 "YOLO score": (f'{s["score"]:.1%}' if s["score"] is not None else "—")}
                for s in report["spaces"]]
        st.dataframe(pd.DataFrame(rows, columns=["Slot","Status","Source","YOLO score"]),
                     use_container_width=True, hide_index=True)

    st.caption("Predictions may miss spaces or misclassify them. This is an educational image-analysis prototype.")

# 8. Show the student's trained CNN and its saved evaluation.
else:
    st.header("Custom CNN evaluation")
    st.caption("Our CNN classifies individual parking-slot crops. YOLO locates slots in full images. "
               "CNN scores are not used to change unverified yellow boxes.")
    first, second = st.columns(2)
    for col, file, caption in [(first,"accuracy_graph.png","Training and validation accuracy"),
                               (second,"loss_graph.png","Training and validation loss")]:
        if (BASE/file).exists():
            col.image(str(BASE/file), caption=caption, use_container_width=True)
    if (BASE/"confusion_matrix.png").exists():
        st.image(str(BASE/"confusion_matrix.png"), caption="Confusion matrix", width=650)
    if (BASE/"classification_report.txt").exists():
        with st.expander("Classification report"):
            st.code((BASE/"classification_report.txt").read_text(encoding="utf-8"))
    if not (BASE/"parksmart_model.keras").exists():
        st.info("Keep parksmart_model.keras in the project folder to use the original CNN.")
    else:
        crop_upload = st.file_uploader("Upload an image cropped to one parking slot",
                                       type=["jpg","jpeg","png"])
        if crop_upload:
            try:
                crop = ImageOps.exif_transpose(Image.open(crop_upload)).convert("RGB")
                st.image(crop, width=230)
                if st.button("Classify slot using our CNN"):
                    with st.spinner("Classifying parking slot"):
                        score = classify_crop(crop, load_cnn())
                    st.write("CNN prediction:", "Occupied" if score >= .5 else "Available")
                    st.write(f"Occupied score: {score:.3f}")
                    st.info("The CNN was trained on PKLot and may be wrong on unfamiliar surfaces and views.")
            except Exception as exc:
                st.error(f"CNN evaluation failed: {exc}")
