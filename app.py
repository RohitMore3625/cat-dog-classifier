import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import time
import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.model import load_classifier, predict_image

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cat · Dog · Human Detector",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #F8FAFC;
}
.stApp {
    background:
        radial-gradient(circle at top left,  rgba(78,205,196,0.15), transparent 30%),
        radial-gradient(circle at top right, rgba(255,107,107,0.15), transparent 30%),
        linear-gradient(135deg, #070B14, #0F172A);
}
#MainMenu, footer, header { visibility: hidden; }

section[data-testid="stSidebar"] {
    background: rgba(10,15,25,0.98);
    border-right: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: rgba(255,255,255,0.04);
    border-radius: 18px;
    padding: 10px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 14px;
    color: #CBD5E1;
    padding: 12px 18px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: rgba(255,255,255,0.10) !important;
    color: white !important;
}
.stButton > button {
    width: 100%;
    border: none;
    border-radius: 14px;
    padding: 0.8rem;
    background: linear-gradient(135deg, #4ECDC4, #14B8A6);
    color: white;
    font-weight: 700;
}
/* Progress bar colors are set per-label via st.progress — override accent */
.stProgress > div > div > div > div {
    border-radius: 30px;
}
img { border-radius: 18px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
COLORS = {"Cat": "#FF6B6B", "Dog": "#4ECDC4", "Human": "#FFE66D"}
EMOJIS = {"Cat": "🐱",      "Dog": "🐶",      "Human": "🧑"}

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding-top:10px;">
        <div style="font-size:2.5rem;">🐾</div>
        <div style="font-size:1.4rem;font-weight:700;color:#F8FAFC;margin-top:6px;">AI Detector</div>
        <div style="color:#94A3B8;font-size:0.9rem;margin-top:4px;">Cat · Dog · Human</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    detection_speed      = st.slider("Detection Speed",      1,   10,  5)
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.info("• MobileNetV2\n• TensorFlow\n• Real-time Detection\n• CPU Optimized")
    st.markdown("---")
    st.success("✅ Upload Image\n\n✅ Camera Capture\n\n✅ Live Detection\n\n✅ Modern UI")

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:1rem 0 2rem;">
    <div style="
        font-family:'Space Mono',monospace;
        font-size:2.8rem;
        font-weight:700;
        background:linear-gradient(135deg,#FF6B6B,#4ECDC4,#FFE66D);
        -webkit-background-clip:text;
        -webkit-text-fill-color:transparent;
        background-clip:text;
        margin-bottom:0.5rem;
    ">🐾 Cat · Dog · Human</div>
    <div style="color:#94A3B8;font-size:1rem;">
        AI-powered real-time image classification system
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# STAT CARDS
# ─────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
for col, icon, title, value in [
    (c1, "⚡", "SPEED",   "Real-time"),
    (c2, "🧠", "MODEL",   "MobileNetV2"),
    (c3, "🎯", "CLASSES", "3 Types"),
]:
    col.markdown(f"""
    <div style="background:rgba(17,24,39,0.78);border:1px solid rgba(255,255,255,0.08);
                border-radius:22px;padding:1.2rem;text-align:center;margin-bottom:1rem;">
        <div style="color:#94A3B8;font-size:0.85rem;font-weight:600;
                    letter-spacing:0.05em;text-transform:uppercase;margin-bottom:6px;">
            {icon} {title}
        </div>
        <div style="font-size:1.35rem;font-weight:700;color:#F8FAFC;">{value}</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_classifier()

with st.spinner("Loading AI model..."):
    model = get_model()

# ─────────────────────────────────────────────────────────────
# RESULT DISPLAY — uses ONLY native Streamlit widgets
# ─────────────────────────────────────────────────────────────
def display_result(result):
    label      = result["label"]
    confidence = result["confidence"]
    probs      = result["probabilities"]

    clr = COLORS[label]
    emj = EMOJIS[label]

    # Label + confidence using native metric
    st.markdown(f"""
    <div style="background:rgba(17,24,39,0.85);border:1px solid rgba(255,255,255,0.09);
                border-radius:24px;padding:1.4rem 1.6rem 0.6rem;">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;">
            <span style="font-size:2rem;">{emj}</span>
            <span style="font-size:1.6rem;font-weight:700;color:{clr};">{label}</span>
        </div>
        <div style="font-size:2.8rem;font-weight:800;color:{clr};margin-bottom:6px;">
            {confidence*100:.1f}%
        </div>
        <div style="color:#94A3B8;font-size:0.9rem;margin-bottom:18px;">Confidence Score</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # Probability bars — native st.progress + columns
    st.markdown(
        "<div style='color:#94A3B8;font-size:0.8rem;font-weight:600;"
        "letter-spacing:0.08em;text-transform:uppercase;margin-bottom:8px;'>"
        "Class Probabilities</div>",
        unsafe_allow_html=True
    )

    for cls, prob in probs.items():
        col_label, col_bar, col_pct = st.columns([1.2, 3, 0.8])
        with col_label:
            st.markdown(
                f"<div style='color:#F8FAFC;padding-top:4px;'>{EMOJIS[cls]} {cls}</div>",
                unsafe_allow_html=True
            )
        with col_bar:
            st.progress(float(prob))
        with col_pct:
            st.markdown(
                f"<div style='color:{COLORS[cls]};font-weight:700;padding-top:4px;"
                f"text-align:right;'>{prob*100:.1f}%</div>",
                unsafe_allow_html=True
            )


# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📁 Upload Image",
    "📷 Capture Photo",
    "🎥 Live Detection",
])

# ── TAB 1 — UPLOAD ──────────────────────────────────────────
with tab1:
    uploaded = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            left, right = st.columns([1.2, 1])
            with left:
                st.image(image, use_container_width=True)
            with right:
                with st.spinner("Analyzing…"):
                    result = predict_image(model, image)
                display_result(result)
        except UnidentifiedImageError:
            st.error("❌ Invalid image file. Please upload a valid JPG, PNG, or WebP.")

# ── TAB 2 — CAMERA ──────────────────────────────────────────
with tab2:
    camera_img = st.camera_input("Capture Image", label_visibility="collapsed")
    if camera_img:
        image = Image.open(camera_img).convert("RGB")
        left, right = st.columns([1.2, 1])
        with left:
            st.image(image, use_container_width=True)
        with right:
            with st.spinner("Analyzing…"):
                result = predict_image(model, image)
            display_result(result)

# ── TAB 3 — LIVE ────────────────────────────────────────────
with tab3:
    st.markdown("### 🎥 Real-time Webcam Detection")

    if "camera_running" not in st.session_state:
        st.session_state.camera_running = False

    left, right = st.columns([2, 1])

    with right:
        start_btn          = st.button("▶ Start Camera")
        stop_btn           = st.button("⏹ Stop Camera")
        result_placeholder = st.empty()

    with left:
        frame_placeholder = st.empty()

    if start_btn:
        st.session_state.camera_running = True
    if stop_btn:
        st.session_state.camera_running = False

    if st.session_state.camera_running:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("⚠️ Unable to access webcam.")
            st.session_state.camera_running = False
        else:
            CV_COLORS = {
                "Cat":   (255, 107, 107),
                "Dog":   (78,  205, 196),
                "Human": (255, 230, 109),
            }
            while st.session_state.camera_running:
                success, frame = cap.read()
                if not success:
                    st.warning("⚠️ Failed to capture frame.")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img   = Image.fromarray(frame_rgb)
                result    = predict_image(model, pil_img)

                label      = result["label"]
                confidence = result["confidence"]

                if confidence >= confidence_threshold:
                    color = CV_COLORS.get(label, (255, 255, 255))
                    cv2.rectangle(frame_rgb, (8, 8), (400, 60), (7, 11, 20), -1)
                    cv2.putText(
                        frame_rgb,
                        f"{label}  {confidence*100:.1f}%",
                        (16, 44),
                        cv2.FONT_HERSHEY_DUPLEX,
                        1.0,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                if confidence >= confidence_threshold:
                    with result_placeholder.container():
                        display_result(result)

                time.sleep(max(0.05, 1 / detection_speed))

            cap.release()

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#94A3B8;padding:1rem;font-size:0.85rem;">
    Built with ❤️ using Streamlit · TensorFlow · OpenCV · MobileNetV2
</div>
""", unsafe_allow_html=True)
