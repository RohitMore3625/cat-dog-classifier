"""
live_detection.py
─────────────────
Helper utilities for the live webcam detection tab.
The main loop lives in app.py; this module provides
auxiliary helpers like the OpenCV face+body detector
that we use as a fallback / fusion signal.
"""

import cv2
import numpy as np
from PIL import Image


# Pre-load Haar cascades once (bundled with OpenCV — no download)
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_body_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_fullbody.xml"
)
_cat_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalcatface.xml"
)


def detect_faces(frame_rgb: np.ndarray):
    """Return list of (x,y,w,h) face bounding boxes."""
    gray  = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return faces if len(faces) else []


def detect_bodies(frame_rgb: np.ndarray):
    """Return list of (x,y,w,h) full-body bounding boxes."""
    gray   = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    bodies = _body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 120))
    return bodies if len(bodies) else []


def detect_cats_opencv(frame_rgb: np.ndarray):
    """Return list of (x,y,w,h) cat-face bounding boxes."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    cats = _cat_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
    return cats if len(cats) else []


def draw_boxes(frame_rgb: np.ndarray, label: str, confidence: float) -> np.ndarray:
    """
    Draw bounding boxes for detected objects overlaid on frame.
    Returns annotated frame.
    """
    out    = frame_rgb.copy()
    h, w   = out.shape[:2]
    colors = {"Cat": (255, 107, 107), "Dog": (78, 205, 196), "Human": (255, 230, 109)}
    color  = colors.get(label, (200, 200, 200))

    # Draw corner-bracket style border
    thickness  = 3
    corner_len = 30

    pts = [
        [(0, 0), (corner_len, 0), (0, corner_len)],
        [(w - corner_len, 0), (w, 0), (w, corner_len)],
        [(0, h - corner_len), (0, h), (corner_len, h)],
        [(w - corner_len, h), (w, h), (w, h - corner_len)],
    ]
    for (p1, p2, p3) in pts:
        cv2.line(out, p1, p2, color, thickness)
        cv2.line(out, p1, p3, color, thickness)

    # Label bar at top
    bar_h = 52
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (13, 13, 13), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)

    emoji_map = {"Cat": "CAT", "Dog": "DOG", "Human": "HUMAN"}
    txt = f"{emoji_map.get(label, label)}  {confidence*100:.1f}%"
    cv2.putText(out, txt, (14, 36), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)

    return out


def fuse_predictions(mobilenet_result: dict, frame_rgb: np.ndarray) -> dict:
    """
    Fuse MobileNetV2 predictions with OpenCV cascade detectors.
    Returns updated result dict with same schema as predict_image().
    """
    probs = dict(mobilenet_result["probabilities"])

    # OpenCV face / body detection gives extra signal for humans
    faces  = detect_faces(frame_rgb)
    bodies = detect_bodies(frame_rgb)
    cats   = detect_cats_opencv(frame_rgb)

    if len(faces) > 0 or len(bodies) > 0:
        probs["Human"] = min(1.0, probs.get("Human", 0) + 0.35 * len(faces) + 0.2 * len(bodies))

    if len(cats) > 0:
        probs["Cat"] = min(1.0, probs.get("Cat", 0) + 0.35 * len(cats))

    # Re-normalise
    total = sum(probs.values()) or 1.0
    probs = {k: v / total for k, v in probs.items()}

    label      = max(probs, key=probs.get)
    confidence = probs[label]

    return {
        "label":         label,
        "confidence":    confidence,
        "probabilities": probs,
    }


def run_live_detection():
    """Placeholder — actual loop is in app.py for Streamlit compatibility."""
    pass
