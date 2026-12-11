"""app.py — Smart Classroom Assistant
CSE383 Computer Vision | Alamein International University
Run: streamlit run app.py
"""
import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import json
import csv
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

import modules.face_module as face_module
from modules.emotion_module import reset_history
from modules.speech_module import record_and_transcribe
from modules.nlp_module import get_topic_emoji

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_JSON = DATA_DIR / "session_log.json"
LOG_CSV  = DATA_DIR / "session_log.csv"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Classroom Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state init ─────────────────────────────────────────────────────────
_DEFAULTS = {
    "running":           False,
    "cam_started":       False,   # True after start_camera() called — never call again until Stop
    "cam_error":         "",
    "session_log":       [],
    "latest_text":       "",
    "latest_topic":      "",
    "latest_conf":       0.0,
    "listening":         False,
    "continuous_listen": False,   # True = keep listening after each question automatically
    "camera_index":      0,
    "proc_n":            3,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.section-header { font-size:1rem; font-weight:700; color:#4F8BF9;
    text-transform:uppercase; letter-spacing:.1em; margin-bottom:.8rem;
    border-bottom:2px solid #4F8BF9; padding-bottom:.3rem; }
.topic-badge { background:linear-gradient(135deg,#4F8BF9,#7C3AED); color:white;
    padding:8px 20px; border-radius:25px; font-size:1.1rem; font-weight:700;
    display:inline-block; margin-top:.5rem; }
.transcript-box { background:#1C2333; border-left:4px solid #4F8BF9; padding:1rem;
    border-radius:0 8px 8px 0; font-style:italic; color:#CBD5E0; min-height:60px; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }
.stButton > button { border-radius:8px !important; font-weight:600 !important;
    transition:all .2s !important; }
.stButton > button:hover { transform:translateY(-1px);
    box-shadow:0 4px 12px rgba(79,139,249,.35) !important; }
[data-testid="stMetricValue"] { color:#4F8BF9 !important; font-weight:700 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def _export_logs(log_entries: list):
    if not log_entries:
        return
    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(log_entries, f, indent=2, ensure_ascii=False)
    with open(LOG_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_entries[0].keys())
        writer.writeheader()
        writer.writerows(log_entries)


# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Smart Classroom")
    st.caption("Alamein International University — CSE383")
    st.divider()

    st.markdown("## ➕ Register Student")
    name_input  = st.text_input("Student Name", placeholder="e.g. Ahmed Ali", key="reg_name")
    photo_input = st.file_uploader("Upload Photo", type=["jpg","jpeg","png"], key="reg_photo")

    if st.button("Register", type="primary", use_container_width=True, key="btn_register"):
        if not name_input:
            st.warning("Please enter a student name.")
        elif photo_input is None:
            st.warning("Please upload a photo.")
        else:
            image_bytes = photo_input.read()
            if not image_bytes:
                st.error("Error: Could not read uploaded file. Please try again.")
            else:
                with st.spinner("Registering student..."):
                    msg = face_module.register_student(name_input.strip(), image_bytes)
                if msg.lower().startswith("success"):
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.divider()

    st.markdown("## 🗑️ Delete Student")
    _del_students = face_module.list_registered_students()
    if _del_students:
        _del_selected = st.selectbox(
            "Select Student to Delete",
            _del_students,
            key="sel_del_student",
        )
        if st.button("🗑️ Delete Student", type="secondary",
                     use_container_width=True, key="btn_delete"):
            _del_msg = face_module.delete_student(_del_selected)
            if _del_msg.lower().startswith("success"):
                st.success(_del_msg)
            else:
                st.error(_del_msg)
            st.rerun()
    else:
        st.caption("No students registered yet.")

    st.divider()
    st.markdown("## ⚙️ Settings")
    cam_idx = st.selectbox("Camera Index", [0, 1, 2], index=0, key="sel_cam_idx")
    st.session_state["camera_index"] = cam_idx
    rec_dur = st.slider("Recording Duration (sec)", 3, 15, 7, key="rec_dur")
    proc_n  = st.slider("Process Every N Frames", 1, 10, 3, key="proc_n",
                        help="Higher = faster, fewer CV updates per second")

    st.divider()
    st.markdown("## 👥 Registered Students")
    registered = face_module.list_registered_students()
    if registered:
        for s in registered:
            st.markdown(f"- {s}")
    else:
        st.caption("No students registered yet.")

    st.divider()
    st.markdown("## 📁 Session Info")
    st.info("Logs saved to:\n`data/session_log.csv`\n`data/session_log.json`")


# ── HEADER ─────────────────────────────────────────────────────────────────────
_, col_title, _ = st.columns([1, 5, 1])
with col_title:
    st.markdown("# 🎓 Smart Classroom Assistant")
    st.caption("Alamein International University — CSE383 Computer Vision · Real-Time AI Monitoring")
st.divider()


# ── METRICS ────────────────────────────────────────────────────────────────────
att_now   = face_module.get_attendance()
n_reg     = len(face_module.list_registered_students())
n_present = sum(1 for v in att_now.values() if v["status"] == "Present")
n_absent  = sum(1 for v in att_now.values() if v["status"] == "Absent")
n_quest   = len(st.session_state["session_log"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("👥 Registered", n_reg)
m2.metric("✅ Present",     n_present)
m3.metric("❌ Absent",      n_absent)
m4.metric("❓ Questions",   n_quest)


# ── CONTROL BUTTONS ────────────────────────────────────────────────────────────
b1, b2, b3, b4 = st.columns(4)

with b1:
    if st.button("▶ Start Session", type="primary",
                 disabled=st.session_state["running"],
                 use_container_width=True, key="btn_start"):
        face_module.stop_camera()
        st.session_state.update({
            "running":           True,
            "cam_started":       False,
            "cam_error":         "",
            "session_log":       [],
            "latest_text":       "",
            "latest_topic":      "",
            "latest_conf":       0.0,
            "continuous_listen": False,
            "listening":         False,
        })
        reset_history()
        st.rerun()

with b2:
    if st.button("⏹ Stop Session",
                 disabled=not st.session_state["running"],
                 use_container_width=True, key="btn_stop"):
        face_module.stop_camera()
        st.session_state["running"]           = False
        st.session_state["cam_started"]       = False
        st.session_state["continuous_listen"] = False
        st.session_state["listening"]         = False
        st.rerun()

with b3:
    # ── CONTINUOUS LISTEN TOGGLE ───────────────────────────────────────────────
    # Shows "🛑 Stop Listening" when continuous mode is ON, "🎙 Listen" when OFF.
    if st.session_state["continuous_listen"]:
        if st.button("🛑 Stop Listening",
                     use_container_width=True,
                     type="primary",
                     key="btn_stop_listen"):
            st.session_state["continuous_listen"] = False
            st.session_state["listening"]         = False
            st.rerun()
    else:
        if st.button("🎙 Listen for Question",
                     disabled=st.session_state["listening"],
                     use_container_width=True,
                     key="btn_listen"):
            st.session_state["continuous_listen"] = True
            st.rerun()  # rerun immediately to show Stop button and trigger handler

with b4:
    if st.button("📥 Export Log",
                 disabled=len(st.session_state["session_log"]) == 0,
                 use_container_width=True, key="btn_export"):
        _export_logs(st.session_state["session_log"])
        st.toast("✅ Log exported to /data/", icon="💾")

st.divider()


# ── START CAMERA EXACTLY ONCE ──────────────────────────────────────────────────
# Guard (cam_started) ensures start_camera() is only called once per session.
if st.session_state["running"] and not st.session_state["cam_started"]:
    _proc_n   = st.session_state.get("proc_n", 3)
    _low_res  = _proc_n <= 2   # 320x240 when process_every is very low (high CPU load)
    face_module.start_camera(
        camera_index=st.session_state.get("camera_index", 0),
        process_every=_proc_n,
        low_res=_low_res,
    )
    st.session_state["cam_started"] = True


# ═══════════════════════════════════════════════════════════════════════════════
#  CAMERA FRAGMENT — rerenders every 100ms, never writes session_state
# ═══════════════════════════════════════════════════════════════════════════════
@st.fragment(run_every=0.5)
def _camera_fragment():
    cam_col, data_col = st.columns([3, 2], gap="medium")

    with cam_col:
        is_live = face_module.is_camera_running()

        if is_live:
            _, _, cam_err = face_module.get_detection_results()
            if cam_err:
                st.error(f"📷 Camera error: {cam_err}")
            else:
                # Camera is running in its own OpenCV window — show status box
                fc = face_module.get_frame_count()
                st.markdown(
                    f'<div style="background:#0E1117;border:2px solid #4ade80;'
                    f'border-radius:12px;padding:40px;text-align:center;">'
                    f'<p style="color:#4ade80;font-weight:700;font-size:1.1rem;margin:0;">'
                    f'📷 Camera running in external window</p>'
                    f'<p style="color:#718096;font-size:0.8rem;margin-top:8px;">'
                    f'Frame #{fc:,} · Annotations shown in OpenCV window · '
                    f'Press <kbd>Q</kbd> in the window or ⏹ Stop Session to close</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            if st.session_state.get("running"):
                st.info("⏳ Starting camera...")
            else:
                st.markdown(
                    '<div style="background:#0E1117;border:2px dashed #2D3748;'
                    'border-radius:12px;padding:60px;text-align:center;color:#4A5568;">'
                    '📷 Press <strong>▶ Start Session</strong> to begin monitoring'
                    '</div>',
                    unsafe_allow_html=True,
                )

    with data_col:
        st.markdown('<p class="section-header">👥 Attendance</p>', unsafe_allow_html=True)
        att = face_module.get_attendance()
        if att:
            rows = [{"Name": v["name"], "Status": v["status"], "Mood": v["mood"]}
                    for v in att.values()]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True, height=200)
        else:
            st.caption("No faces detected yet.")

        face_res, _, _ = face_module.get_detection_results()
        if face_res:
            names = [r["name"] for r in face_res if r["name"] != "Unknown"]
            if names:
                st.success(f"🎯 Detected: {', '.join(names)}")


_camera_fragment()


# ── SPEECH + NLP RESULTS ───────────────────────────────────────────────────────
st.divider()
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.markdown('<p class="section-header">🎙 Last Question</p>', unsafe_allow_html=True)
    txt = st.session_state.get("latest_text", "")
    st.markdown(
        f'<div class="transcript-box">{txt if txt else "No question recorded yet."}</div>',
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown('<p class="section-header">🏷 Topic Detected</p>', unsafe_allow_html=True)
    topic = st.session_state.get("latest_topic", "")
    conf  = st.session_state.get("latest_conf",  0.0)
    if topic:
        emoji = get_topic_emoji(topic)
        st.markdown(
            f'<div class="topic-badge">{emoji} {topic}</div>'
            f'<p style="color:#718096;font-size:.85rem;margin-top:.5rem;">'
            f'Confidence: {conf*100:.1f}%</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p style="color:#4A5568;font-style:italic;">'
            'Topic will appear after speech is recorded.</p>',
            unsafe_allow_html=True,
        )


# ── SESSION LOG ────────────────────────────────────────────────────────────────
st.divider()
st.markdown('<p class="section-header">📊 Session Log</p>', unsafe_allow_html=True)

with st.expander("View Full Log", expanded=False):
    log = st.session_state["session_log"]
    if log:
        st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True, height=250)
        with st.expander("🔍 Raw JSON"):
            st.json(log)
    else:
        st.info("No entries yet. Start a session and ask a question.")


# ══════════════════════════════════════════════════════════════════════════════
#  LISTEN HANDLER — runs on every rerun while continuous_listen is True
#
#  Flow:
#    1. User presses "🎙 Listen for Question" → continuous_listen=True → rerun
#    2. This block fires: records audio, transcribes, saves result → rerun
#    3. On next rerun, continuous_listen is still True → records again → loop
#    4. User presses "🛑 Stop Listening" → continuous_listen=False → loop ends
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.get("continuous_listen") and not st.session_state["listening"]:
    st.session_state["listening"] = True
    dur = st.session_state.get("rec_dur", 7)

    listen_status = st.empty()
    n_so_far = len(st.session_state["session_log"])
    listen_status.info(
        f"🎙 Listening... (question #{n_so_far + 1}) — "
        f"speak now, stops after silence. Press **🛑 Stop Listening** to end."
    )

    result_text, result_topic, result_conf = record_and_transcribe(duration=dur)

    listen_status.empty()
    st.session_state["listening"] = False

    if result_text:
        st.session_state["latest_text"]  = result_text
        st.session_state["latest_topic"] = result_topic
        st.session_state["latest_conf"]  = result_conf
        entry = {
            "timestamp":  datetime.now().strftime("%H:%M:%S"),
            "question":   result_text,
            "topic":      result_topic,
            "confidence": f"{result_conf * 100:.1f}%",
        }
        st.session_state["session_log"].append(entry)
        st.toast(f"✅ #{len(st.session_state['session_log'])} — {result_topic}", icon="📝")
    else:
        st.toast("⚠️ No speech detected — listening again...", icon="🎙")

    # Rerun: if continuous_listen is still True, this block fires again → loop
    # If user pressed Stop Listening during recording, continuous_listen=False → stops
    st.rerun()