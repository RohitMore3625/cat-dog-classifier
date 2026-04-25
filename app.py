import streamlit as st
import numpy as np
from PIL import Image
import cv2
import time
from utils.model import load_classifier, predict_image
from utils.live_detection import run_live_detection
import tempfile
import os

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cat · Dog · Human Detector",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

:root {
    --cat: #FF6B6B;
    --dog: #4ECDC4;
    --human: #FFE66D;
    --bg: #0D0D0D;
    --card: #1A1A1A;
    --border: #2A2A2A;
    --text: #F0F0F0;
    --muted: #666;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background-color: var(--bg); }

h1, h2, h3 { font-family: 'Space Mono', monospace; }

/* Header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-size: 2.6rem;
    font-weight: 700;
    letter-spacing: -1px;
    margin-bottom: 0.4rem;
    background: linear-gradient(135deg, var(--cat), var(--dog), var(--human));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    letter-spacing: 0.5px;
}

/* Tab pills */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: var(--card);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    padding: 8px 16px;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: var(--border) !important;
    color: var(--text) !important;
}

/* Cards */
.result-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.8rem;
    margin-top: 1.2rem;
}
.label-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 50px;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.label-cat { background: rgba(255,107,107,0.15); color: var(--cat); border: 1px solid var(--cat); }
.label-dog { background: rgba(78,205,196,0.15); color: var(--dog); border: 1px solid var(--dog); }
.label-human { background: rgba(255,230,109,0.15); color: var(--human); border: 1px solid var(--human); }

.conf-bar-bg {
    background: var(--border);
    border-radius: 50px;
    height: 8px;
    margin: 4px 0 12px;
}
.conf-bar-fill {
    height: 8px;
    border-radius: 50px;
    transition: width 0.6s ease;
}

/* Upload area */
.stFileUploader {
    border: 2px dashed var(--border) !important;
    border-radius: 16px !important;
    background: var(--card) !important;
    padding: 1rem !important;
}

/* Buttons */
.stButton > button {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    padding: 10px 24px;
    letter-spacing: 0.5px;
    transition: all 0.2s;
    width: 100%;
}
.stButton > button:hover {
    border-color: var(--dog);
    color: var(--dog);
    background: rgba(78,205,196,0.05);
}

/* Live detection frame */
.live-frame {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1rem;
    text-align: center;
}

.stat-row {
    display: flex;
    gap: 1rem;
    margin-top: 1rem;
}
.stat-box {
    flex: 1;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.stat-num {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
}
.stat-label { color: var(--muted); font-size: 0.78rem; margin-top: 2px; }

/* Divider */
hr { border-color: var(--border); }

/* Sidebar */
.css-1d391kg { background: var(--card); }

/* Info boxes */
.stInfo, .stWarning, .stSuccess, .stError {
    border-radius: 10px;
}

/* Camera input */
.stCameraInput { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🐾 Cat · Dog · Human</h1>
    <p>Deep learning classifier powered by MobileNetV2 &nbsp;·&nbsp; Real-time detection</p>
</div>
""", unsafe_allow_html=True)

# ─── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_classifier()

with st.spinner("Loading model weights..."):
    model = get_model()

# ─── Helper: Display Result ─────────────────────────────────────────────────────
def display_result(result):
    label = result["label"]
    conf  = result["confidence"]
    probs = result["probabilities"]

    color_map = {"Cat": "cat", "Dog": "dog", "Human": "human"}
    emoji_map = {"Cat": "🐱", "Dog": "🐶", "Human": "🧑"}
    hex_map   = {"Cat": "#FF6B6B", "Dog": "#4ECDC4", "Human": "#FFE66D"}

    css_cls = color_map[label]
    emoji   = emoji_map[label]
    hex_col = hex_map[label]

    st.markdown(f"""
    <div class="result-card">
        <span class="label-badge label-{css_cls}">{emoji} {label}</span>
        <div style="font-size:2.2rem; font-family:'Space Mono',monospace; font-weight:700; margin-bottom:1.2rem;">
            {conf*100:.1f}% <span style="font-size:1rem; color:var(--muted);">confidence</span>
        </div>
    """, unsafe_allow_html=True)

    for cls, prob in probs.items():
        bar_col = hex_map[cls]
        st.markdown(f"""
        <div style="margin-bottom:4px;">
            <div style="display:flex; justify-content:space-between; font-size:0.82rem;">
                <span>{emoji_map[cls]} {cls}</span>
                <span style="font-family:'Space Mono',monospace;">{prob*100:.1f}%</span>
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill" style="width:{prob*100:.1f}%; background:{bar_col};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ─── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📁  Upload Image", "📷  Capture Photo", "🎥  Live Detection"])

# ═══════════════════════════════════════════════════════
# TAB 1 — Upload
# ═══════════════════════════════════════════════════════
with tab1:
    st.markdown("#### Upload an image")
    st.markdown("<p style='color:var(--muted); font-size:0.85rem;'>Supports JPG, PNG, JPEG, WEBP · Max 10 MB</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

    if uploaded:
        col_img, col_res = st.columns([1, 1], gap="large")
        with col_img:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, use_container_width=True, caption="Uploaded image")
        with col_res:
            with st.spinner("Analysing..."):
                result = predict_image(model, img)
            display_result(result)

# ═══════════════════════════════════════════════════════
# TAB 2 — Camera Capture
# ═══════════════════════════════════════════════════════
with tab2:
    st.markdown("#### Take a photo")
    st.markdown("<p style='color:var(--muted); font-size:0.85rem;'>Click the camera button to capture and classify</p>", unsafe_allow_html=True)

    camera_img = st.camera_input("", label_visibility="collapsed")

    if camera_img:
        col_img2, col_res2 = st.columns([1, 1], gap="large")
        with col_img2:
            img2 = Image.open(camera_img).convert("RGB")
            st.image(img2, use_container_width=True, caption="Captured image")
        with col_res2:
            with st.spinner("Analysing..."):
                result2 = predict_image(model, img2)
            display_result(result2)

# ═══════════════════════════════════════════════════════
# TAB 3 — Live Detection
# ═══════════════════════════════════════════════════════
with tab3:
    st.markdown("#### Live Detection")
    st.markdown("<p style='color:var(--muted); font-size:0.85rem;'>Real-time webcam classification — detects Cat, Dog, or Human every second</p>", unsafe_allow_html=True)

    col_ctrl, col_info = st.columns([1, 2], gap="large")

    with col_ctrl:
        start_btn = st.button("▶  Start Camera", key="start")
        stop_btn  = st.button("⏹  Stop Camera",  key="stop")

        st.markdown("""
        <div class="result-card" style="margin-top:1rem;">
            <p style="color:var(--muted); font-size:0.82rem; line-height:1.6;">
                • Captures a frame every <b>1 second</b><br>
                • Uses the same MobileNetV2 classifier<br>
                • Works with built-in or USB webcam<br>
                • Press <b>Stop Camera</b> to end session
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_info:
        live_placeholder   = st.empty()
        result_placeholder = st.empty()
        stats_placeholder  = st.empty()

    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "live_counts" not in st.session_state:
        st.session_state.live_counts = {"Cat": 0, "Dog": 0, "Human": 0}

    if start_btn:
        st.session_state.live_running = True
        st.session_state.live_counts  = {"Cat": 0, "Dog": 0, "Human": 0}

    if stop_btn:
        st.session_state.live_running = False

    if st.session_state.live_running:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("❌ Could not access webcam. Make sure it's connected and permissions are granted.")
            st.session_state.live_running = False
        else:
            frame_count = 0
            try:
                while st.session_state.live_running:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("⚠️ Frame capture failed.")
                        break

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img   = Image.fromarray(frame_rgb)

                    # classify every frame
                    result = predict_image(model, pil_img)
                    label  = result["label"]
                    conf   = result["confidence"]

                    st.session_state.live_counts[label] += 1
                    frame_count += 1

                    # Overlay on frame
                    hex_map = {"Cat": (255, 107, 107), "Dog": (78, 205, 196), "Human": (255, 230, 109)}
                    color   = hex_map[label]
                    cv2.rectangle(frame_rgb, (10, 10), (340, 60), (26, 26, 26), -1)
                    cv2.putText(frame_rgb, f"{label}  {conf*100:.1f}%",
                                (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2)

                    live_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                    # Result card
                    emoji_map = {"Cat": "🐱", "Dog": "🐶", "Human": "🧑"}
                    result_placeholder.markdown(f"""
                    <div class="result-card" style="margin-top:0;">
                        <div style="font-size:1.1rem; font-family:'Space Mono',monospace;">
                            {emoji_map[label]} <b>{label}</b> &nbsp;·&nbsp; {conf*100:.1f}%
                        </div>
                        <div style="color:var(--muted); font-size:0.8rem; margin-top:4px;">Frame #{frame_count}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Stats
                    counts = st.session_state.live_counts
                    stats_placeholder.markdown(f"""
                    <div class="stat-row">
                        <div class="stat-box">
                            <div class="stat-num" style="color:#FF6B6B;">🐱 {counts['Cat']}</div>
                            <div class="stat-label">Cat frames</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-num" style="color:#4ECDC4;">🐶 {counts['Dog']}</div>
                            <div class="stat-label">Dog frames</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-num" style="color:#FFE66D;">🧑 {counts['Human']}</div>
                            <div class="stat-label">Human frames</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    time.sleep(1)

                    # Re-check stop flag
                    if not st.session_state.get("live_running", False):
                        break

            finally:
                cap.release()
                live_placeholder.info("📷 Camera stopped.")

# ─── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:var(--muted); font-size:0.78rem; font-family:'Space Mono',monospace; padding: 1rem 0;">
    Built with Streamlit · MobileNetV2 · OpenCV &nbsp;|&nbsp; No dataset download needed
</div>
""", unsafe_allow_html=True)
