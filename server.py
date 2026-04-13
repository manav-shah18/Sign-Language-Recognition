"""
Flask web server for Sign Language Recognition Dashboard
Optimized for low latency - fixes letter display + sentence building
Changes:
  - Detects each letter exactly once per gesture (no repeats while holding)
  - Plays a beep sound on every confirmed letter
  - Does NOT require removing hand to detect next letter — just hold new sign
"""

from flask import Flask, Response, jsonify
import cv2
import numpy as np
import pickle
import threading
import time
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    PredictionSmoother, extract_hand_landmarks, get_bounding_box,
    get_label_dict, process_gesture, FrameRateCounter
)

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

app = Flask(__name__)

# ─── Tunable constants ───────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.6
SMOOTHING_WINDOW     = 5      # increased from 3 for better accuracy
CONFIRMATION_DELAY   = 1.0   # seconds to hold a sign before it's added (increased from 0.6)
CAMERA_W, CAMERA_H   = 640, 480
JPEG_QUALITY         = 65
TARGET_FPS           = 30

# How long (seconds) you must show a DIFFERENT sign before the same letter
# can be accepted again. Prevents accidental repeats while keeping hand on screen.
REPEAT_LOCKOUT       = 1.2

# ─── Global State ────────────────────────────────────────────────────────────
state = {
    "running": False,
    "sentence": "",
    "current_letter": "-",
    "confidence": 0.0,
    "fps": 0.0,
    "is_hand_detected": False,
    "is_confirmed": False,
    "model_loaded": False,
    "error": None,
    "history": [],
    "letter_start_time": None,
    "last_confirmed_letter": None,
    # NEW: tracks whether current letter has already been committed this hold
    "letter_committed": False,
}

model       = None
detector    = None
smoother    = PredictionSmoother(window_size=SMOOTHING_WINDOW)
fps_counter = FrameRateCounter()
label_dict  = get_label_dict()

_encoded_frame = None
_frame_event   = threading.Event()


# ─── Sound ───────────────────────────────────────────────────────────────────
def play_beep():
    """
    Play a short confirmation beep.
    Works on Windows (winsound) and Linux/Mac (os beep or paplay).
    Runs in a separate thread so it never blocks the camera loop.
    """
    def _beep():
        try:
            import winsound
            winsound.Beep(1000, 120)
            return
        except ImportError:
            pass
        try:
            # Linux: use paplay if available
            os.system("paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null &")
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


# ─── Load Model ──────────────────────────────────────────────────────────────
def load_model():
    global model, detector
    try:
        with open("model.p", "rb") as f:
            d = pickle.load(f)
        model = d["model"]
        state["model_loaded"] = True
        print("OK Classifier loaded")
    except Exception as e:
        state["error"] = f"Model load failed: {e}"
        print(f"ERROR {e}"); return False

    try:
        base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            running_mode=vision.RunningMode.IMAGE,
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("OK MediaPipe loaded")
    except Exception as e:
        state["error"] = f"MediaPipe load failed: {e}"
        print(f"ERROR {e}"); return False

    return True


# ─── Camera / Inference Loop ─────────────────────────────────────────────────
def camera_loop():
    global _encoded_frame

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    encode_params  = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    frame_interval = 1.0 / TARGET_FPS

    while state["running"]:
        t0 = time.monotonic()

        ret, frame = cap.read()
        if not ret:
            time.sleep(0.005)
            continue

        frame = cv2.flip(frame, 1)

        # Single detection pass — result reused for prediction AND bbox drawing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection = detector.detect(mp_image)

        is_hand         = bool(detection.hand_landmarks)
        raw_letter      = None
        smoothed_letter = None
        confidence      = 0.0
        is_confirmed    = False

        if is_hand:
            features = extract_hand_landmarks(detection)
            if features is not None:
                pred_class = model.predict([features])[0]
                proba      = model.predict_proba([features])[0]
                confidence = float(np.max(proba))

                if confidence >= CONFIDENCE_THRESHOLD:
                    raw_letter = label_dict.get(pred_class, "?")

                    smoothed, avg_conf, confirmed = smoother.add_prediction(pred_class, confidence)
                    if smoothed is not None:
                        smoothed_letter = label_dict.get(smoothed, "?")
                        confidence      = avg_conf
                        is_confirmed    = confirmed

            # Draw bounding box
            x1, y1, x2, y2 = get_bounding_box(detection, frame.shape)
            color = (0, 255, 80) if confidence >= CONFIDENCE_THRESHOLD else (50, 50, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cl = 16
            for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                cv2.line(frame, (cx, cy), (cx + dx*cl, cy),         color, 3)
                cv2.line(frame, (cx, cy), (cx,          cy + dy*cl), color, 3)

        # ── Sentence building (KEY CHANGES HERE) ──────────────────────────
        if smoothed_letter is None:
            # No confident hand reading — reset timers
            state["letter_start_time"] = None
            state["letter_committed"]  = False
            # Clear last_confirmed_letter only when hand fully leaves frame.
            # This allows a NEW letter to be detected without removing hand,
            # but prevents phantom resets from brief low-confidence frames.
            if not is_hand:
                state["last_confirmed_letter"] = None
                smoother.reset()

        else:
            # ── New letter sign detected (different from last committed) ──
            if smoothed_letter != state["last_confirmed_letter"]:
                # Reset everything for fresh detection
                state["letter_start_time"]    = time.monotonic()
                state["last_confirmed_letter"] = smoothed_letter
                state["letter_committed"]      = False

            # ── Commit letter — only if not already committed this hold ──
            if (
                is_confirmed
                and not state["letter_committed"]
                and state["letter_start_time"] is not None
                and (time.monotonic() - state["letter_start_time"]) >= CONFIRMATION_DELAY
            ):
                prev = state["sentence"]
                state["sentence"] = process_gesture(state["sentence"], smoothed_letter)

                # Mark as committed so it won't fire again while hand stays
                state["letter_committed"] = True

                if state["sentence"] != prev:
                    state["history"].append({
                        "letter": smoothed_letter,
                        "time":   time.strftime("%H:%M:%S")
                    })
                    state["history"] = state["history"][-20:]

                    # Play beep on successful commit
                    play_beep()

        # ── Update shared state ────────────────────────────────────────────
        state["current_letter"]   = raw_letter or smoothed_letter or "-"
        state["confidence"]       = round(confidence, 3)
        state["is_hand_detected"] = is_hand
        state["is_confirmed"]     = is_confirmed
        state["fps"]              = round(fps_counter.update(), 1)

        # Encode and signal
        ok, buf = cv2.imencode(".jpg", frame, encode_params)
        if ok:
            _encoded_frame = buf.tobytes()
            _frame_event.set()

        elapsed = time.monotonic() - t0
        sleep   = frame_interval - elapsed
        if sleep > 0:
            time.sleep(sleep)

    cap.release()
    _encoded_frame = None
    _frame_event.set()


# ─── MJPEG Stream ─────────────────────────────────────────────────────────────
def _wrap(data):
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"

def _make_blank():
    img = np.zeros((CAMERA_H, CAMERA_W, 3), dtype=np.uint8)
    cv2.putText(img, "Camera Offline", (CAMERA_W//2 - 130, CAMERA_H//2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 60, 60), 2)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return buf.tobytes()

def generate_frames():
    blank = _make_blank()
    while True:
        data = _encoded_frame
        if data is None:
            yield _wrap(blank)
            _frame_event.wait(timeout=0.5)
            _frame_event.clear()
            continue
        yield _wrap(data)
        _frame_event.wait(timeout=0.05)
        _frame_event.clear()


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
def api_status():
    return jsonify({
        "running":          state["running"],
        "sentence":         state["sentence"],
        "current_letter":   state["current_letter"],
        "confidence":       state["confidence"],
        "fps":              state["fps"],
        "is_hand_detected": state["is_hand_detected"],
        "is_confirmed":     state["is_confirmed"],
        "model_loaded":     state["model_loaded"],
        "error":            state["error"],
        "history":          state["history"][-10:],
    })

@app.route("/api/start", methods=["POST"])
def api_start():
    global smoother
    if not state["model_loaded"]:
        if not load_model():
            return jsonify({"ok": False, "error": state["error"]})
    if not state["running"]:
        state["running"]           = True
        state["letter_committed"]  = False
        smoother = PredictionSmoother(window_size=SMOOTHING_WINDOW)
        threading.Thread(target=camera_loop, daemon=True).start()
    return jsonify({"ok": True})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    state["running"] = False
    return jsonify({"ok": True})

@app.route("/api/clear", methods=["POST"])
def api_clear():
    state["sentence"]              = ""
    state["history"]               = []
    state["current_letter"]        = "-"
    state["letter_committed"]      = False
    state["last_confirmed_letter"] = None
    state["letter_start_time"]     = None
    smoother.reset()
    return jsonify({"ok": True})

@app.route("/api/space", methods=["POST"])
def api_space():
    state["sentence"] = process_gesture(state["sentence"], "SPACE")
    return jsonify({"ok": True, "sentence": state["sentence"]})

@app.route("/api/delete", methods=["POST"])
def api_delete():
    state["sentence"] = process_gesture(state["sentence"], "DELETE")
    return jsonify({"ok": True, "sentence": state["sentence"]})

@app.route("/api/save", methods=["POST"])
def api_save():
    ts    = int(time.time())
    fname = f"sentence_{ts}.txt"
    with open(fname, "w") as f:
        f.write(state["sentence"].strip())
    return jsonify({"ok": True, "file": fname})

@app.route("/")
def index():
    with open("index.html", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    print("\n Sign Language Recognition - Web Dashboard")
    print("-" * 50)
    print("Open: http://localhost:5000")
    print("-" * 50)
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)