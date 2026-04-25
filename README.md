# 🐾 Cat · Dog · Human Classifier

> A deep learning app that classifies cats, dogs, and humans — with real-time webcam detection. No dataset download required.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📁 **Upload Image** | Drag & drop any JPG / PNG / WEBP image for classification |
| 📷 **Capture Photo** | Take a selfie or snap via webcam directly in the app |
| 🎥 **Live Detection** | Real-time webcam feed with per-second classification overlay |
| 🤖 **Zero Downloads** | Uses pretrained MobileNetV2 (ImageNet) — no extra dataset needed |
| 🔀 **Fusion Model** | Combines MobileNetV2 + OpenCV Haar cascades for higher accuracy |

---

## 🏗️ Architecture

```
cat-dog-classifier/
├── app.py                  # Streamlit UI — all three tabs
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Dark theme config
├── utils/
│   ├── __init__.py
│   ├── model.py            # MobileNetV2 loader + ImageNet → label mapping
│   └── live_detection.py   # OpenCV cascade helpers + fusion logic
└── README.md
```

### How classification works (no dataset needed)

```
PIL Image
    │
    ▼
MobileNetV2 (ImageNet weights, frozen)
    │
    ▼
Top-10 ImageNet predictions
    │
    ▼
Synset → Label mapping
  • 100+ dog breed synsets  → Dog
  • 8   cat synsets         → Cat
  • face / person keywords  → Human
    │
    ▼ (optional fusion)
OpenCV Haar Cascades
  • haarcascade_frontalface_default  → boost Human
  • haarcascade_fullbody             → boost Human
  • haarcascade_frontalcatface       → boost Cat
    │
    ▼
Final probabilities  {Cat, Dog, Human}
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/cat-dog-classifier.git
cd cat-dog-classifier
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First run will download MobileNetV2 weights (~14 MB) from the Keras CDN automatically.

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## ☁️ Deploy on Streamlit Community Cloud (Free)

1. Push your repo to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, and `app.py`.
4. Click **Deploy** — done in ~2 minutes!

> **Webcam / Live Detection** requires HTTPS (Streamlit Cloud handles this automatically).

---

## 🔧 Configuration

Edit `.streamlit/config.toml` to change theme colours, upload limits, etc.

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Base model | MobileNetV2 |
| Weights | ImageNet (1000 classes) |
| Input size | 224 × 224 |
| Parameters | ~3.4 M |
| Inference time | ~50 ms / image (CPU) |
| Fine-tuned? | ❌ No — zero-shot via synset mapping |

### Improving accuracy (optional fine-tuning)

If you want higher accuracy you can fine-tune on a labelled dataset:

```python
# Example snippet — not required to run the app
from utils.model import load_classifier
base = load_classifier()
base.trainable = True   # unfreeze top layers
# ... add custom head, compile, fit on your data
```

Free datasets to consider:
- [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

---

## 📸 Screenshots

> Upload Tab · Capture Tab · Live Detection Tab

*(Add your own screenshots here after running the app)*

---

## 🤝 Contributing

PRs are welcome! Please open an issue first for major changes.

---

## 📄 License

MIT © 2024 — feel free to use, modify, and distribute.
