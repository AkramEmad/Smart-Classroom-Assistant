"""
speech_module.py — Whisper STT + NLP topic classification
Runs BLOCKING in the main Streamlit thread.
NEVER call record_and_transcribe() from a background thread.

Improvements applied:
- Whisper model upgraded: base → small (more accurate, still CPU-fast)
- Audio preprocessing: amplitude normalization + 80 Hz high-pass filter
- Deterministic Whisper decode: language="en", beam_size=5, temperature=0.0
- Filler-word stripping: removes common Whisper hallucinations on silence
- VAD silence threshold raised: 0.001 → 0.005
"""
import os
import re
import tempfile
import numpy as np

os.environ["PYTHONIOENCODING"] = "utf-8"

SAMPLE_RATE   = 16_000
WHISPER_MODEL = "small"   # ↑ upgraded from "base" for better accuracy

# Cache so model loads only once
_whisper_model = None

# Common Whisper hallucinations when the mic captures near-silence
_FILLER_PATTERNS = re.compile(
    r"^(thank you\.?|thanks\.?|you\.?|\.+|\s+|,+)$",
    re.IGNORECASE,
)


def _load_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        print(f"[speech_module] Loading Whisper '{WHISPER_MODEL}' model...")
        _whisper_model = whisper.load_model(WHISPER_MODEL)
        print("[speech_module] ✅ Whisper ready.")
    return _whisper_model


def _highpass_filter(audio: np.ndarray, cutoff_hz: float = 80.0,
                     order: int = 4, sample_rate: int = 16_000) -> np.ndarray:
    """Apply a Butterworth high-pass filter to reduce low-frequency noise."""
    try:
        from scipy.signal import butter, lfilter
        nyq = sample_rate / 2.0
        normal_cutoff = cutoff_hz / nyq
        b, a = butter(order, normal_cutoff, btype="high", analog=False)
        return lfilter(b, a, audio).astype(np.float32)
    except ImportError:
        return audio   # scipy not installed — skip filter gracefully


def record_and_transcribe(duration: int = 7) -> tuple:
    """
    Record audio from the default microphone, transcribe with Whisper,
    and classify the topic with the NLP module.

    Returns (text: str, topic: str, confidence: float).
    Returns ("", "", 0.0) on any failure.

    MUST be called from the MAIN Streamlit thread only.
    """
    try:
        import sounddevice as sd
        import soundfile as sf

        print(f"[speech_module] Recording for up to {duration}s (VAD) ...")

        # Record (blocking)
        audio_data = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=None,
            blocking=True,
        )
        audio_np = audio_data.flatten()
        max_amp  = float(np.max(np.abs(audio_np)))
        print(f"[speech_module] Recorded. Max amplitude: {max_amp:.4f}")

        # ── Silence gate (raised threshold: 0.005) ──────────────────────────
        if max_amp < 0.005:
            print("[speech_module] Audio too quiet — nothing detected.")
            return ("", "", 0.0)

        # ── Audio preprocessing ─────────────────────────────────────────────
        # 1. Amplitude normalization
        audio_np = audio_np / max_amp

        # 2. High-pass filter at 80 Hz (removes hum, HVAC noise, etc.)
        audio_np = _highpass_filter(audio_np, cutoff_hz=80.0, order=4,
                                    sample_rate=SAMPLE_RATE)

        # Write to temp WAV file
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)
        sf.write(tmp_path, audio_np, SAMPLE_RATE, subtype="PCM_16")

        # ── Transcribe with deterministic Whisper settings ──────────────────
        model  = _load_whisper()
        result = model.transcribe(
            tmp_path,
            fp16=False,
            language="en",
            temperature=0.0,          # deterministic (no sampling)
            best_of=5,                # beam candidates
            beam_size=5,              # beam search width
            condition_on_previous_text=False,  # ignore prior context
        )
        text = (
            result.get("text", "")
            .encode("utf-8", errors="replace")
            .decode("utf-8")
            .strip()
        )
        print(f"[speech_module] Raw transcription: '{text}'")

        # Clean up temp file
        try:
            os.remove(tmp_path)
        except Exception:
            pass

        # ── Filler-word / hallucination stripping ───────────────────────────
        if _FILLER_PATTERNS.match(text):
            print("[speech_module] Filler/hallucination detected — discarding.")
            return ("", "", 0.0)

        if not text:
            return ("", "", 0.0)

        print(f"[speech_module] Final text: '{text}'")

        # NLP classification
        from modules.nlp_module import classify_topic
        nlp = classify_topic(text)
        return (text, nlp["topic"], nlp["confidence"])

    except ImportError as e:
        print(f"[speech_module] Missing library: {e}")
        print("  Install with: pip install sounddevice soundfile openai-whisper scipy")
        return ("", "", 0.0)
    except Exception as e:
        print(f"[speech_module] error: {e}")
        return ("", "", 0.0)


def list_microphones() -> list:
    """Return a list of available input devices for debugging."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        return [
            f"[{i}] {d['name']}"
            for i, d in enumerate(devices)
            if d.get("max_input_channels", 0) > 0
        ]
    except Exception as e:
        return [f"Error listing devices: {e}"]