# 🎾 Padel Vision – AI Detection Platform

Upload padel match videos and get AI-annotated output with:
- **Player tracking** (bounding boxes + movement trails)
- **Ball detection** (trajectory trail)
- **Speed metrics** (km/h per player and ball)
- **Court overlay**
- **HUD stats** per frame

---

## 🚀 Quick Start (3 steps)

### 1 — Install dependencies
```bash
cd padel_detection
pip install -r requirements.txt
```

> **Note:** `ultralytics` will automatically download the YOLOv8 weights
> (`yolov8n.pt` etc.) on first run. Requires internet connection the first time.

### 2 — Run the server
```bash
python app.py
```

### 3 — Open in browser
```
http://localhost:5000
```

---

## 📁 Project Structure

```
padel_detection/
├── app.py            ← Flask web server & job manager
├── detection.py      ← YOLOv8 detection + tracking engine
├── requirements.txt  ← Python dependencies
├── templates/
│   └── index.html    ← Web UI (upload + results)
├── static/
│   ├── css/style.css ← Dark sport-tech UI styles
│   └── js/main.js    ← Upload, progress, results logic
├── uploads/          ← Incoming videos (auto-created)
└── outputs/          ← Annotated MP4 + JSON stats (auto-created)
```

---

## ⚙️ Detection Config

| Option | Default | Description |
|---|---|---|
| Detect Players | ✅ | Bounding boxes + ID trails |
| Detect Ball | ✅ | Ball circle + trajectory |
| Court Overlay | ✅ | Transparent court lines |
| Speed Tracking | ✅ | km/h labels on players & ball |
| Model Size | Nano | n / s / m / l (speed vs accuracy) |
| Confidence | 50% | Detection threshold |

---

## 🤖 Demo Mode

If `ultralytics` is not installed, the system runs in **demo mode** with
synthetic player and ball movements so you can test the full pipeline without
a GPU or model download.

---

## 🐍 Python Version

Tested with Python 3.10+. Recommended: Python 3.11.

---

## 📦 Optional: GPU Acceleration

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

YOLOv8 will automatically use CUDA if available.

---

## 📊 Output

Each job produces:
- `{job_id}_output.mp4` — annotated video
- `{job_id}_stats.json` — detection statistics (frames, speeds, counts)
