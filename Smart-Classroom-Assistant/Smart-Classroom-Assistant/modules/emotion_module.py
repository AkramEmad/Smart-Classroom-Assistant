"""
emotion_module.py
=================
Emotion detection using DeepFace.

Analyses the dominant emotion of each detected face in a frame.
Returns one of: happy, sad, angry, surprise, fear, disgust, neutral.

Key design decisions:
- Uses detector_backend="skip" when a pre-cropped face region is passed,
  so DeepFace doesn't re-detect — faster and avoids double-detection.
- Results are smoothed over a configurable rolling window to prevent
  frame-to-frame jitter (e.g., flickering between "happy" and "neutral").
- Graceful fallback to "neutral" if detection fails.
"""

import numpy as np
from collections import deque, defaultdict

# ── Rolling emotion history per face (keyed by approximate position) ──
_emotion_history: dict[str, deque] = defaultdict(lambda: deque(maxlen=5))

EMOTION_EMOJI = {
    "happy":    "😊",
    "sad":      "😢",
    "angry":    "😠",
    "surprise": "😲",
    "fear":     "😨",
    "disgust":  "🤢",
    "neutral":  "😐",
}


def detect_emotions(frame: np.ndarray,
                    face_boxes: list[tuple] | None = None) -> list[dict]:
    """
    Run emotion detection on a BGR frame.

    Parameters
    ----------
    frame      : full BGR camera frame
    face_boxes : optional list of (x, y, w, h) tuples — if provided, each
                 face crop is analysed individually (faster). If None,
                 DeepFace analyses the full frame.

    Returns
    -------
    List of dicts:
        box      : (x, y, w, h)
        emotion  : str  dominant emotion label
        emoji    : str  emoji representation
        scores   : dict all emotion confidence scores
    """
    results = []

    try:
        from deepface import DeepFace

        if face_boxes:
            for (x, y, w, h) in face_boxes:
                face_crop = frame[y:y+h, x:x+w]
                if face_crop.size == 0:
                    continue

                emotion, scores = _analyse_crop(DeepFace, face_crop)
                emotion = _smooth_emotion(f"{x//20},{y//20}", emotion)

                results.append({
                    "box":     (x, y, w, h),
                    "emotion": emotion,
                    "emoji":   EMOTION_EMOJI.get(emotion, "😐"),
                    "scores":  scores,
                })
        else:
            # Full-frame analysis — let DeepFace detect faces internally
            try:
                analysis = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=False,
                    silent=True,
                )
                if not isinstance(analysis, list):
                    analysis = [analysis]

                for entry in analysis:
                    region = entry.get("region", {})
                    x = region.get("x", 0)
                    y = region.get("y", 0)
                    w = region.get("w", 0)
                    h = region.get("h", 0)
                    emotion = entry.get("dominant_emotion", "neutral").lower()
                    scores  = entry.get("emotion", {})
                    emotion = _smooth_emotion(f"{x//20},{y//20}", emotion)

                    results.append({
                        "box":     (x, y, w, h),
                        "emotion": emotion,
                        "emoji":   EMOTION_EMOJI.get(emotion, "😐"),
                        "scores":  scores,
                    })

            except Exception as full_err:
                print(f"[emotion_module] Full-frame analysis failed: {full_err}")

    except ImportError:
        print("[emotion_module] DeepFace not installed. Run: pip install deepface")
    except Exception as e:
        print(f"[emotion_module] detect_emotions error: {e}")

    return results


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

def _analyse_crop(DeepFace, crop: np.ndarray) -> tuple[str, dict]:
    """
    Analyse a single pre-cropped face image.
    Returns (dominant_emotion, scores_dict).
    """
    try:
        analysis = DeepFace.analyze(
            img_path=crop,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=False,
            silent=True,
        )
        if isinstance(analysis, list):
            analysis = analysis[0]

        emotion = analysis.get("dominant_emotion", "neutral").lower()
        scores  = analysis.get("emotion", {})
        return emotion, scores

    except Exception as e:
        print(f"[emotion_module] _analyse_crop error: {e}")
        return "neutral", {}


def _smooth_emotion(key: str, new_emotion: str) -> str:
    """
    Append the new emotion reading to the rolling history for `key`
    and return the most common emotion across the last N frames.
    This prevents single-frame jitter.
    """
    _emotion_history[key].append(new_emotion)
    history = list(_emotion_history[key])
    # Return the mode (most frequent)
    return max(set(history), key=history.count)


def reset_history():
    """Clear the smoothing history (call at session start)."""
    _emotion_history.clear()


def format_emotion_display(emotion: str) -> str:
    """Return a nicely formatted string: emoji + capitalized label."""
    emoji = EMOTION_EMOJI.get(emotion, "😐")
    return f"{emoji} {emotion.capitalize()}"
