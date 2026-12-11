# Smart Classroom Assistant — Project Report

**Course:** CSE383 Computer Vision  
**Institution:** Alamein International University  
**Semester:** Spring 2026  
**Stack:** Python · DeepFace · OpenAI Whisper · Hugging Face Transformers · Streamlit

---

## 1. Overview

Smart Classroom Assistant is real-time AI monitoring system for university classrooms. System detects student faces, tracks attendance, reads emotions, transcribes spoken questions, and classifies question topics — all from single Streamlit dashboard.

---

## 2. System Architecture

```mermaid
graph TD
    A[🎓 Streamlit Dashboard<br/>app.py] --> B[Face Panel<br/>Attendance]
    A --> C[Speech<br/>Transcript]
    A --> D[Session Log]

    B --> E[face_module.py]
    B --> F[emotion_module.py]
    C --> G[speech_module.py]
    D --> H[nlp_module.py]

    G --> H
```

Three background threads run concurrently:

| Thread | Role |
|--------|------|
| `camera_display` | Reads webcam frames at full speed (30 fps), annotates, pushes to shared buffer |
| `recognition` | Runs DeepFace every N frames — face ID + emotion |
| `camera_window` | Renders OpenCV window independently of browser latency |

Thread-safe shared state via `threading.Lock` — zero `st.session_state` writes from background threads.

---

## 3. Modules

### 3.1 Face Module (`face_module.py`)

**Tech:** DeepFace (Facenet model) + OpenCV

**Registration flow:**
1. Student name + photo uploaded via sidebar
2. DeepFace extracts 128-d Facenet embedding
3. Embedding saved to `data/encodings.pkl`

**Recognition flow:**

```mermaid
flowchart LR
    F[Frame] --> EF["extract_faces()\nOpenCV backend"]
    EF --> SZ{w,h ≥ 60px?}
    SZ -->|No| SKIP[Skip]
    SZ -->|Yes| EMB["Facenet embedding\n128-d vector"]
    EMB --> COS["Cosine similarity\nvs all stored"]
    COS --> THR{score ≥ 0.55?}
    THR -->|No| UNK["Unknown"]
    THR -->|Yes| SM["Smooth name\n3-frame window"]
    SM --> ATT["Update Attendance\nPresent + mood"]
```


**Performance knobs:**
- MJPEG codec: ~60% lower CPU decode vs raw YUV
- `CAP_PROP_BUFFERSIZE = 1`: drops stale frames immediately
- Low-res mode (320×240) auto-enabled when `process_every ≤ 2`
- `process_every N` slider: recognition runs every Nth frame

---

### 3.2 Emotion Module (`emotion_module.py`)

**Tech:** DeepFace emotion classifier

**Design choices:**
- Pre-cropped face regions passed with `detector_backend="skip"` → no double-detection overhead
- Rolling history window (last 5 frames) per face → mode vote smooths jitter
- Fallback to `"neutral"` on any error

**Output labels:** `happy · sad · angry · surprise · fear · disgust · neutral`

---

### 3.3 Speech Module (`speech_module.py`)

**Tech:** OpenAI Whisper (`small` model) + sounddevice + scipy

**Pipeline per question:**

```mermaid
flowchart TD
    A([🎙 Mic Input]) --> B["sounddevice.rec()\nblocki, 3–15 s"]
    B --> C{max_amp\n≥ 0.005?}
    C -->|No| D["Return empty\n'no speech'"]
    C -->|Yes| E["Normalize amplitude\ndivide by max"]
    E --> F["Butterworth HPF\n80 Hz, order 4"]
    F --> G["Write temp WAV\nPCM_16"]
    G --> H["Whisper.transcribe()\nlang=en, beam=5, temp=0"]
    H --> I{Filler\npattern?}
    I -->|Match| D
    I -->|No match| J["classify_topic()\nnlp_module"]
    J --> K([text, topic, confidence])
```


**Model:** Upgraded from `base` → `small` for accuracy. Cached after first load.

**Continuous listen mode:** Streamlit rerun loop — records → transcribes → reruns → records again until user presses Stop.

---

### 3.4 NLP Module (`nlp_module.py`)

**Tech:** Hugging Face `facebook/bart-large-mnli` (zero-shot classification)

**Topic labels:**

```
Computer Vision · Deep Learning · Neural Networks · Machine Learning
Statistics · Data Science · Mathematics · Programming · Physics · Other
```

**Hybrid classification:**

```mermaid
flowchart TD
    T[Student question text] --> W["Wrap: 'The student asked: <text>'"]
    W --> ZS["bart-large-mnli\nzero-shot, multi_label=True"]
    ZS --> SC{top score\n≥ 0.30?}
    SC -->|Yes| OUT["Return ZS result"]
    SC -->|No| KW["Keyword score\nbilingual map"]
    KW --> BL["Blend\n0.6 × ZS + 0.4 × keyword"]
    BL --> OUT2["Return blended result"]
```


**Arabic-English bilingual:** keyword map includes Arabic equivalents (e.g., `صورة` for Computer Vision, `شبكة` for Neural Networks).

---

## 4. Data Flow

```mermaid
flowchart TD
    CAM([📷 Webcam]) --> T1

    subgraph Threads["Background Threads"]
        T1["camera_display thread\nCapture + annotate @ 30fps"]
        T2["recognition thread\nDeepFace every N frames"]
        T3["camera_window thread\nOpenCV imshow"]
    end

    T1 -->|raw_frame| T2
    T1 -->|annotated frame| T3

    T2 --> DF1["DeepFace.extract_faces()"]
    DF1 --> DF2["Facenet embedding\ncosine similarity"]
    DF2 --> DF3["detect_emotions()\npre-cropped"]
    DF3 --> SH[("Shared Buffer\nface_results\nemo_results\nattendance")]

    SH -->|0.5s fragment refresh| UI["Streamlit UI\nAttendance Table"]

    MIC([🎙 Microphone]) --> SD["sounddevice.rec()\nmain thread, blocking"]
    SD --> SG{Silence\ngate}
    SG -->|amplitude ≥ 0.005| PRE["Normalize + 80Hz\nhigh-pass filter"]
    SG -->|too quiet| DROP["Discard"]
    PRE --> WH["Whisper transcribe\nbeam=5, temp=0"]
    WH --> NLP["bart-large-mnli\nzero-shot classify"]
    NLP --> LOG["session_state\nupdate → rerender"]
```

---

## 5. Session Log

Every transcribed question appended to log:

```json
{
  "timestamp": "10:32:15",
  "question": "Can you explain how convolution works?",
  "topic": "Computer Vision",
  "confidence": "91.3%"
}
```

Exported as both `data/session_log.json` and `data/session_log.csv`.

---

## 6. Configuration

| Setting | Default | Adjust via |
|---------|---------|------------|
| Camera index | 0 | Sidebar dropdown |
| Process every N frames | 3 | Sidebar slider |
| Recording duration | 7 s | Sidebar slider |
| Whisper model size | `small` | `speech_module.py` |
| NLP topics | 10 labels | `nlp_module.py` |
| Face confidence threshold | 0.55 | `face_module.py` |

---

## 7. Installation

```bash
# 1. Virtual environment
python -m venv venv && venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install ffmpeg (Windows)
winget install ffmpeg

# 4. Run
streamlit run app.py
```

**First-run downloads (cached locally):**
- Whisper `small` model — ~460 MB
- `facebook/bart-large-mnli` — ~1.6 GB
- DeepFace Facenet weights — ~100 MB

---

## 8. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| DeepFace over dlib/face_recognition | Zero Windows build-tool dependency; single pip install |
| Three-thread camera architecture | Display never blocked by DeepFace latency |
| Whisper offline STT | No API key; works without internet after first download |
| Zero-shot NLP + keyword hybrid | Handles low-confidence edge cases; bilingual support |
| `multi_label=True` in zero-shot | Independent sigmoid scores → better probability spread vs softmax |
| Cosine similarity for face matching | Scale-invariant; better than Euclidean for high-dim embeddings |
| Rolling window smoothing (faces + emotions) | Eliminates frame-to-frame flicker in fast video |

---

## 9. Limitations & Future Work

- **Single microphone:** one question at a time; no speaker diarization
- **Offline-only:** Whisper + BART run locally; no cloud API
- **Lighting sensitivity:** DeepFace face detection degrades in low light
- **English-primary:** Whisper forced to `language="en"`; Arabic speech unsupported
- **Future:** multi-speaker STT, Arabic Whisper model, cloud dashboard, automated quiz generation from session log

---

## 10. Team

Alamein International University — Faculty of Computer Science & Engineering  
Course: CSE383 Computer Vision | Final Project — Spring 2026
