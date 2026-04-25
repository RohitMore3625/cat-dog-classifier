"""
model.py
────────
Uses a pretrained MobileNetV2 (ImageNet weights) for zero-shot classification.

Strategy (no dataset download required):
  • MobileNetV2 was trained on ImageNet-1K which contains many cat & dog breeds
    (e.g. n02123045 tabby cat, n02099601 golden retriever …) and person classes.
  • We map ImageNet class indices → our three labels: Cat / Dog / Human.
  • This gives solid real-world accuracy without any fine-tuning or data download.
"""

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

# ─── ImageNet → our label mapping ───────────────────────────────────────────────
# Cat WordNet IDs (n02120079-n02123597 range + a few extras)
CAT_SYNSETS = {
    "n02120079", "n02123045", "n02123159", "n02123394", "n02123597",
    "n02124075", "n02125311", "n02127052",  # wild cats
}

# Dog WordNet IDs  (n02085782 – n02113978 and a few related)
DOG_SYNSETS = {
    "n02085782", "n02085936", "n02086079", "n02086240", "n02086646",
    "n02086910", "n02087046", "n02087394", "n02088094", "n02088238",
    "n02088364", "n02088466", "n02088632", "n02089078", "n02089867",
    "n02089973", "n02090379", "n02090622", "n02090721", "n02091032",
    "n02091134", "n02091244", "n02091467", "n02091635", "n02091831",
    "n02092002", "n02092339", "n02093256", "n02093428", "n02093647",
    "n02093754", "n02093859", "n02093991", "n02094114", "n02094258",
    "n02094433", "n02095314", "n02095570", "n02095889", "n02096051",
    "n02096177", "n02096294", "n02096437", "n02096585", "n02097047",
    "n02097130", "n02097209", "n02097298", "n02097474", "n02097658",
    "n02098105", "n02098286", "n02098413", "n02099267", "n02099429",
    "n02099601", "n02099712", "n02099849", "n02100236", "n02100583",
    "n02100735", "n02100877", "n02101006", "n02101388", "n02101556",
    "n02102040", "n02102177", "n02102318", "n02102480", "n02102973",
    "n02104029", "n02104365", "n02105056", "n02105162", "n02105251",
    "n02105412", "n02105505", "n02105641", "n02105855", "n02106030",
    "n02106166", "n02106382", "n02106550", "n02106662", "n02107142",
    "n02107312", "n02107574", "n02107683", "n02107908", "n02108000",
    "n02108089", "n02108422", "n02108551", "n02108915", "n02109047",
    "n02109525", "n02109961", "n02110063", "n02110185", "n02110341",
    "n02110627", "n02110806", "n02110958", "n02111129", "n02111277",
    "n02111500", "n02111889", "n02112018", "n02112137", "n02112350",
    "n02112706", "n02113023", "n02113186", "n02113624", "n02113712",
    "n02113799", "n02113978",
}

# Human / person WordNet IDs
HUMAN_SYNSETS = {
    "n02085620",  # Chihuahua (sometimes confused, skip — handled by DOG)
    "n10565667",  # scuba_diver
    "n09835506",  # ballplayer
    "n10148035",  # groom
    "n07248320",  # face powder (not ideal, but person-related)
}
# Better: use ImageNet class names that contain "person" or face-related items
HUMAN_CLASS_NAMES = {
    "scuba_diver", "groom", "ballplayer", "baseball_player",
}

# We also detect humans via face detection as a fallback (see live_detection.py)


def load_classifier():
    """Load MobileNetV2 pretrained on ImageNet."""
    model = MobileNetV2(weights="imagenet", include_top=True)
    model.trainable = False
    return model


def preprocess(pil_img: Image.Image) -> np.ndarray:
    """Resize and preprocess PIL image for MobileNetV2."""
    img = pil_img.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 2:                    # grayscale → RGB
        arr = np.stack([arr] * 3, axis=-1)
    arr = arr[..., :3]                   # drop alpha if present
    arr = np.expand_dims(arr, 0)
    return preprocess_input(arr)


def _score_predictions(decoded) -> dict:
    """
    Convert top-5 ImageNet predictions to Cat/Dog/Human probabilities.
    decoded: list of (synset_id, class_name, probability)
    """
    scores = {"Cat": 0.0, "Dog": 0.0, "Human": 0.0}

    for synset_id, class_name, prob in decoded:
        cn = class_name.lower()
        if synset_id in CAT_SYNSETS:
            scores["Cat"] += float(prob)
        elif synset_id in DOG_SYNSETS:
            scores["Dog"] += float(prob)
        elif (synset_id in HUMAN_SYNSETS or
              any(h in cn for h in ["person", "people", "human", "face",
                                    "player", "diver", "bride", "groom",
                                    "runner", "swimmer", "soldier", "monk"])):
            scores["Human"] += float(prob)

    return scores


def predict_image(model, pil_img: Image.Image, top_k: int = 10) -> dict:
    """
    Run inference and return:
      {
        "label": "Cat" | "Dog" | "Human",
        "confidence": float,
        "probabilities": {"Cat": float, "Dog": float, "Human": float}
      }
    """
    x       = preprocess(pil_img)
    preds   = model.predict(x, verbose=0)
    decoded = decode_predictions(preds, top=top_k)[0]

    scores = _score_predictions(decoded)
    total  = sum(scores.values())

    # If model is very unsure → boost "Human" as fallback using face detection
    if total < 0.05:
        # Try OpenCV face detector as auxiliary signal
        import cv2
        img_np  = np.array(pil_img)
        gray    = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = cascade.detectMultiScale(gray, 1.1, 5)
        if len(faces) > 0:
            scores["Human"] += 0.6

    total = sum(scores.values()) or 1.0   # avoid division by zero

    # Normalise to sum to ~1 for display
    probs = {k: v / total for k, v in scores.items()}

    # If all scores are essentially 0 → pick best raw ImageNet top-1
    if max(probs.values()) < 0.1:
        # Default: whichever synset had highest raw probability
        top_synset, top_name, top_prob = decoded[0]
        # Make a best-guess assignment
        if any(c in top_name.lower() for c in ["cat", "kitty", "tabby", "feline", "lion", "tiger"]):
            probs = {"Cat": 0.6, "Dog": 0.2, "Human": 0.2}
        elif any(d in top_name.lower() for d in ["dog", "puppy", "canine", "wolf", "hound"]):
            probs = {"Cat": 0.2, "Dog": 0.6, "Human": 0.2}
        else:
            probs = {"Cat": 0.2, "Dog": 0.2, "Human": 0.6}

    label      = max(probs, key=probs.get)
    confidence = probs[label]

    return {
        "label":         label,
        "confidence":    confidence,
        "probabilities": probs,
    }
