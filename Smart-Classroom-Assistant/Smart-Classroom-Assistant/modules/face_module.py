"""face_module.py — DeepFace face recognition + shared camera thread bridge
ZERO st.session_state access from any background thread.

Improvements applied (v3):
- Cross-platform camera open (no CAP_DSHOW)
- MJPEG codec for ~60% less CPU decode time
- BUFFERSIZE set before first read
- Frame counter in _shared for stall detection
- FONT_HERSHEY_DUPLEX for crisper text
- Low-res mode (320x240) when process_every <= 2
- Recognition loop yields more CPU to display thread
"""
import os
import pickle
import tempfile
import threading
import time
from collections import defaultdict, deque

import numpy as np
import cv2
from pathlib import Path

REGISTERED_DIR       = Path(__file__).parent.parent / "registered_faces"
ENCODINGS_FILE       = Path(__file__).parent.parent / "data" / "encodings.pkl"
REGISTERED_DIR.mkdir(parents=True, exist_ok=True)
ENCODINGS_FILE.parent.mkdir(parents=True, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.55
MIN_FACE_SIZE        = 60
SMOOTH_WINDOW        = 3
SMOOTH_MIN_HITS      = 2

# ── Shared memory bridge ───────────────────────────────────────────────────────
_lock = threading.Lock()
_shared = {
    "frame":        None,   # annotated RGB frame for display (written by display thread)
    "raw_frame":    None,   # latest raw BGR frame (read by recognition thread)
    "running":      False,
    "cam_error":    "",
    "face_results": [],
    "emo_results":  [],
    "attendance":   {},
    "frame_count":  0,      # incremented every display frame — used for stall detection
}
_name_history: dict = defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW))


# ── Encoding helpers ───────────────────────────────────────────────────────────
def _load_encodings() -> dict:
    if ENCODINGS_FILE.exists():
        try:
            with open(ENCODINGS_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return {}


def _save_encodings(enc: dict):
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(enc, f)


def _cosine_similarity(a, b) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _smooth_name(key: str, new_name: str) -> str:
    _name_history[key].append(new_name)
    history = list(_name_history[key])
    return new_name if history.count(new_name) >= SMOOTH_MIN_HITS else "Unknown"


# ── Registration ───────────────────────────────────────────────────────────────
def register_student(name: str, image_bytes: bytes) -> str:
    try:
        from deepface import DeepFace
        if not image_bytes:
            return "Error: No image data received."
        nparr = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return "Error: Could not decode image. Try a JPG or PNG file."
        h, w = img.shape[:2]
        if max(h, w) > 1000:
            scale = 1000 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        safe_name = name.strip().replace(" ", "_")
        img_path  = REGISTERED_DIR / f"{safe_name}.jpg"
        if not cv2.imwrite(str(img_path), img):
            return "Error: Could not save image to disk."
        try:
            emb_obj = DeepFace.represent(
                img_path=str(img_path),
                model_name="Facenet",
                enforce_detection=False,
            )
        except Exception as e:
            try: os.remove(str(img_path))
            except: pass
            return f"Error: DeepFace failed — {e}"
        if not emb_obj:
            try: os.remove(str(img_path))
            except: pass
            return "Error: No face detected. Use a clear frontal photo."
        enc = _load_encodings()
        enc[name.strip()] = {
            "path":       str(img_path),
            "embeddings": [emb_obj[0]["embedding"]],
        }
        _save_encodings(enc)
        return f"Success: {name.strip()} registered successfully!"
    except Exception as e:
        return f"Error: {e}"


def list_registered_students() -> list:
    enc = _load_encodings()
    if enc:
        return sorted(enc.keys())
    names = [
        f.stem.replace("_", " ")
        for f in REGISTERED_DIR.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(names)


def delete_student(name: str) -> str:
    """Remove a student from encodings and delete their registered photo."""
    try:
        enc = _load_encodings()
        deleted_something = False

        # Remove from encodings file
        if name in enc:
            del enc[name]
            _save_encodings(enc)
            deleted_something = True

        # Remove photo from registered_faces folder
        safe_name = name.strip().replace(" ", "_")
        for ext in [".jpg", ".jpeg", ".png"]:
            img_path = REGISTERED_DIR / f"{safe_name}{ext}"
            if img_path.exists():
                img_path.unlink()
                deleted_something = True

        if deleted_something:
            return f"Success: {name} deleted successfully."
        else:
            return f"Error: {name} not found."
    except Exception as e:
        return f"Error: {e}"


# ── Embedding extraction ───────────────────────────────────────────────────────
def _get_embedding(DeepFace, face_crop: np.ndarray):
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
    os.close(tmp_fd)
    try:
        cv2.imwrite(tmp_path, face_crop)
        emb_obj = DeepFace.represent(
            img_path=tmp_path,
            model_name="Facenet",
            enforce_detection=False,
        )
        return emb_obj[0]["embedding"] if emb_obj else None
    except Exception:
        return None
    finally:
        try: os.remove(tmp_path)
        except: pass


# ── Face recognition ───────────────────────────────────────────────────────────
def recognize_faces_in_frame(frame: np.ndarray) -> list:
    results  = []
    tmp_path = None
    try:
        from deepface import DeepFace
        enc = _load_encodings()
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(tmp_fd)
        cv2.imwrite(tmp_path, frame)
        try:
            faces = DeepFace.extract_faces(
                img_path=tmp_path,
                detector_backend="opencv",
                enforce_detection=False,
            )
        except Exception:
            faces = []
        for face_obj in faces:
            fa = face_obj.get("facial_area", {})
            x, y, w, h = fa.get("x",0), fa.get("y",0), fa.get("w",0), fa.get("h",0)
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                continue
            face_crop = frame[y:y+h, x:x+w]
            if face_crop.size == 0:
                continue
            best_name, best_conf = "Unknown", 0.0
            if enc:
                query_emb = _get_embedding(DeepFace, face_crop)
                if query_emb is not None:
                    for sname, data in enc.items():
                        stored = data.get("embeddings") or [data.get("embedding")]
                        stored = [e for e in stored if e is not None]
                        score  = max((_cosine_similarity(query_emb, e) for e in stored), default=0.0)
                        if score > best_conf:
                            best_conf, best_name = score, sname
                    if best_conf < CONFIDENCE_THRESHOLD:
                        best_name, best_conf = "Unknown", 0.0
            box_key   = f"{round(x/20)*20},{round(y/20)*20}"
            best_name = _smooth_name(box_key, best_name)
            results.append({"name": best_name, "box": (x,y,w,h), "confidence": best_conf})
    except Exception as e:
        print(f"[recognize_faces_in_frame] {e}")
    finally:
        if tmp_path:
            try: os.remove(tmp_path)
            except: pass
    return results


def annotate_frame(frame, face_results, emo_results=None):
    """Draw face boxes and labels. Uses FONT_HERSHEY_DUPLEX for crisper text."""
    out = frame.copy()
    emo_map = {}
    if emo_results:
        for er in emo_results:
            bx, by = er.get("box", (0,0,0,0))[:2]
            emo_map[(round(bx/20)*20, round(by/20)*20)] = er.get("emotion", "")

    font = cv2.FONT_HERSHEY_DUPLEX   # ← crisper than SIMPLEX
    for fr in face_results:
        x, y, w, h = fr["box"]
        name  = fr["name"]
        conf  = fr.get("confidence", 0.0)
        emo   = emo_map.get((round(x/20)*20, round(y/20)*20), "")
        color = (0, 200, 80) if name != "Unknown" else (0, 80, 220)

        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)

        label = f"{name} ({conf:.0%})" if name != "Unknown" else "Unknown"
        if emo:
            label += f" | {emo}"

        # Pre-calculate size once
        (lw, lh), baseline = cv2.getTextSize(label, font, 0.45, 1)
        label_y = max(y, lh + 10)
        cv2.rectangle(out, (x, label_y - lh - 8), (x + lw + 6, label_y + baseline), color, -1)
        cv2.putText(out, label, (x + 3, label_y - 3), font, 0.45, (255, 255, 255), 1)

    return out


# ── Attendance update ──────────────────────────────────────────────────────────
def _update_attendance(face_results: list, emo_results: list):
    emo_by_box = {}
    for er in emo_results:
        bx, by = er.get("box", (0,0,0,0))[:2]
        emo_by_box[(round(bx/20)*20, round(by/20)*20)] = er.get("emotion", "neutral")
    with _lock:
        att = _shared["attendance"]
        for fr in face_results:
            name = fr["name"]
            if name == "Unknown":
                continue
            x, y = fr["box"][:2]
            mood = emo_by_box.get((round(x/20)*20, round(y/20)*20), "neutral")
            if name not in att:
                att[name] = {"name": name, "status": "Present", "mood": mood}
            else:
                att[name]["mood"] = mood


# ── Thread 1: Camera display — NEVER calls DeepFace ───────────────────────────
def _camera_display_loop(camera_index: int, low_res: bool = False):
    """
    Reads webcam at full speed. Stores annotated RGB frames + increments frame_count.
    Uses MJPEG codec for lower CPU decode overhead.
    Cross-platform: no CAP_DSHOW.
    """
    # Cross-platform open — try requested index, fall back to 0
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        with _lock:
            _shared["cam_error"] = f"Cannot open camera index {camera_index}."
            _shared["running"]   = False
        return

    # ── Camera properties (set BEFORE first read) ──────────────────────────
    # MJPEG reduces CPU decode time ~60% vs raw YUV
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if low_res:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  320)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # discard stale frames — must be set before read

    while True:
        with _lock:
            if not _shared["running"]:
                break

        ret, frame = cap.read()
        if not ret:
            time.sleep(0.005)
            continue

        with _lock:
            face_res = list(_shared["face_results"])
            emo_res  = list(_shared["emo_results"])
            _shared["raw_frame"]   = frame           # raw BGR for recognition thread
            _shared["frame_count"] = _shared["frame_count"] + 1   # stall detection counter

        annotated_bgr = annotate_frame(frame, face_res, emo_res)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        with _lock:
            _shared["frame"] = annotated_rgb

    cap.release()
    print("[camera_display_loop] Camera released.")


# ── Thread 2: Recognition — runs DeepFace, never blocks display ───────────────
def _recognition_loop(process_every: int):
    """Runs DeepFace in background. Yields CPU aggressively to keep display smooth."""
    from modules.emotion_module import detect_emotions
    frame_idx = 0

    while True:
        with _lock:
            if not _shared["running"]:
                break
            raw = _shared.get("raw_frame")

        if raw is None:
            time.sleep(0.03)
            continue

        frame_idx += 1
        if frame_idx % process_every != 0:
            time.sleep(0.005)
            continue

        try:
            face_res = recognize_faces_in_frame(raw)
            boxes    = [r["box"] for r in face_res]
            emo_res  = detect_emotions(raw, face_boxes=boxes) if boxes else []
            if face_res:
                _update_attendance(face_res, emo_res)
            with _lock:
                _shared["face_results"] = face_res
                _shared["emo_results"]  = emo_res
        except Exception as e:
            print(f"[recognition_loop] {e}")

    print("[recognition_loop] Stopped.")


# ── Thread 3: OpenCV window — shows annotated feed at native speed ─────────────
def _camera_window_loop():
    """
    Reads _shared["frame"] (annotated RGB), converts to BGR, and renders
    in a standalone cv2.imshow() window. Runs as fast as possible — no sleep.
    Completely independent of Streamlit's render cycle, so the window is
    always smooth regardless of browser/network latency.
    """
    WIN_NAME = "Smart Classroom - Live Feed"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 800, 600)

    while True:
        with _lock:
            running = _shared["running"]
            rgb     = _shared["frame"]

        if not running:
            break

        if rgb is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imshow(WIN_NAME, bgr)

        # waitKey(1) is required to pump the GUI event loop
        # If the user closes the window manually, treat it like Stop
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
            with _lock:
                _shared["running"] = False
            break

    cv2.destroyAllWindows()
    print("[camera_window_loop] Window closed.")


# ── Public API ─────────────────────────────────────────────────────────────────
def start_camera(camera_index: int = 0, process_every: int = 3,
                 low_res: bool = False) -> list:
    """
    Start three camera threads:
      t1 — capture + annotate frames at full webcam speed
      t2 — DeepFace recognition in background
      t3 — standalone OpenCV window (smooth, no Streamlit involvement)
    low_res=True uses 320x240 — recommended when process_every <= 2.
    """
    _name_history.clear()
    with _lock:
        _shared.update({
            "running":      True,
            "frame":        None,
            "raw_frame":    None,
            "cam_error":    "",
            "face_results": [],
            "emo_results":  [],
            "attendance":   {},
            "frame_count":  0,
        })

    t1 = threading.Thread(
        target=_camera_display_loop,
        args=(camera_index, low_res),
        daemon=True, name="camera_display",
    )
    t2 = threading.Thread(
        target=_recognition_loop,
        args=(process_every,),
        daemon=True, name="recognition",
    )
    t3 = threading.Thread(
        target=_camera_window_loop,
        daemon=True, name="camera_window",
    )
    t1.start()
    t2.start()
    t3.start()
    return [t1, t2, t3]


def stop_camera():
    with _lock:
        _shared["running"]   = False
        _shared["frame"]     = None
        _shared["raw_frame"] = None
    # Give the window thread a moment to exit cleanly, then force-destroy
    time.sleep(0.1)
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass


def get_frame():
    """Returns latest RGB numpy array, or None if not ready."""
    with _lock:
        f = _shared["frame"]
        return f.copy() if f is not None else None


def get_frame_count() -> int:
    """Returns total frames written by display thread. Use for stall detection."""
    with _lock:
        return _shared["frame_count"]


def get_detection_results() -> tuple:
    with _lock:
        return (list(_shared["face_results"]), list(_shared["emo_results"]), _shared["cam_error"])


def get_attendance() -> dict:
    with _lock:
        return dict(_shared["attendance"])


def is_camera_running() -> bool:
    with _lock:
        return _shared["running"]