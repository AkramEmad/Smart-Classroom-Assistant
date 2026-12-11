# 🎓 Smart Classroom Assistant — Setup Guide

**Course:** CSE383 Computer Vision | Alamein International University  
**Stack:** Python · DeepFace · OpenAI Whisper · Hugging Face · Streamlit

---

## 📁 Project Structure

```
Computer Vision Project/
├── app.py                          ← Main Streamlit dashboard
├── requirements.txt                ← All dependencies
├── modules/
│   ├── __init__.py
│   ├── face_module.py              ← DeepFace: registration + recognition
│   ├── emotion_module.py           ← DeepFace: emotion detection
│   ├── speech_module.py            ← Whisper: mic capture + transcription
│   └── nlp_module.py               ← Hugging Face: zero-shot classification
├── data/
│   ├── session_log.json            ← Auto-generated session log
│   └── session_log.csv             ← Auto-generated session log
├── registered_faces/               ← Student photos (uploaded via UI)
└── README.md
```

---

## ⚙️ Installation (Windows)

### Step 1 — Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 2 — Upgrade pip
```bash
python -m pip install --upgrade pip
```

### Step 3 — Install All Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** The first run will download:
> - OpenAI Whisper `base` model (~145 MB)
> - Hugging Face `facebook/bart-large-mnli` model (~1.6 GB)
> - DeepFace model weights (~100 MB)
>
> These are cached locally and only download **once**.

### Step 4 — Run the App
```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

---

## 🛠️ Windows-Specific Notes

### sounddevice (microphone capture)
`sounddevice` installs cleanly via pip on Windows — no extra steps needed.
If you get a `PortAudio` error, install it via conda:
```bash
conda install -c conda-forge python-sounddevice
```

### DeepFace (replaces face_recognition + dlib)
DeepFace installs cleanly on Windows with a single pip command:
```bash
pip install deepface tf-keras
```
No Visual Studio build tools or dlib compilation required.

### OpenAI Whisper (offline speech recognition)
Whisper requires `ffmpeg` for some audio formats.  
Install ffmpeg via winget:
```bash
winget install ffmpeg
```
Or download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.  
*(Not required for WAV files from sounddevice — only needed for MP3/M4A input.)*

### PyTorch (CPU version — smaller download)
If torch is slow to install, use the CPU-only wheel:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 🚀 How to Use the App

### 1. Register Students (Before Session)
- Open the **sidebar** on the left.
- Enter the student's **Full Name**.
- Upload a clear **face photo** (JPG or PNG).
- Click **➕ Register**.
- Repeat for all students.

### 2. Start a Session
- Click **▶ Start Session** at the top.
- The live camera feed will open with:
  - **Bounding boxes** around detected faces
  - **Name labels** for recognized students
  - **Mood labels** from emotion detection
- The **Attendance Table** updates in real time.

### 3. Record a Student Question
- Click **🎙️ Listen for Question**.
- The student speaks their question (default: 7 seconds recording).
- The transcription appears in the Speech panel.
- The **Topic Classification** panel immediately shows the predicted subject.

### 4. Stop the Session
- Click **⏹ Stop Session**.
- All students **not detected** are automatically marked **Absent**.

### 5. Export the Log
- Click **💾 Export Log**.
- Both `data/session_log.json` and `data/session_log.csv` are saved.

---

## 📊 Output Log Format

### JSON (`data/session_log.json`)
```json
[
  {
    "timestamp": "10:32:15",
    "question": "Can you explain how convolution works?",
    "topic": "Computer Vision",
    "confidence": "91.3%",
    "language": "en"
  }
]
```

### CSV (`data/session_log.csv`)
```
timestamp,question,topic,confidence,language
10:32:15,"Can you explain how convolution works?",Computer Vision,91.3%,en
10:45:02,"What is gradient descent?",Machine Learning,88.7%,en
```

---

## 🧩 Module Summary

| Module | Library | Purpose |
|--------|---------|---------|
| `face_module.py` | DeepFace (Facenet model) | Face registration + recognition → attendance |
| `emotion_module.py` | DeepFace | Dominant emotion per face with smoothing |
| `speech_module.py` | OpenAI Whisper + sounddevice | Mic recording → offline transcription |
| `nlp_module.py` | Hugging Face Transformers | Zero-shot topic classification |

---

## 🔧 Configuration

You can adjust these settings **inside the app sidebar**:

| Setting | Default | Effect |
|---------|---------|--------|
| Process every N frames | 3 | Higher = faster but less frequent CV updates |
| Recording duration | 7 sec | How long the mic listens per question |

To change the **Whisper model size**, edit `speech_module.py`:
```python
WHISPER_MODEL = "base"   # options: tiny, base, small, medium, large
```

To change **NLP topics**, edit `nlp_module.py`:
```python
CANDIDATE_TOPICS = ["Computer Vision", "Machine Learning", ...]
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| Camera not opening | Check webcam is connected; try changing `cv2.VideoCapture(0)` to `(1)` in `app.py` |
| No face detected on registration | Use a well-lit, front-facing photo with a clear face |
| Whisper returns empty text | Speak louder/clearer; increase recording duration in sidebar |
| NLP model download fails | Check internet connection; model downloads once to `~/.cache/huggingface/` |
| `sounddevice` error | Run `pip install sounddevice` or use conda as described above |
| DeepFace slow on first run | Normal — it downloads model weights once and caches them |

---

## 👥 Team

Alamein International University — Faculty of Computer Science & Engineering  
Course: CSE383 Computer Vision | Final Project — Spring 2026
