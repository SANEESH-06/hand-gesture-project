import os
os.environ["GLOG_minloglevel"] = "3"          # silence MediaPipe C++ logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"     # silence TF logs

import cv2
import mediapipe as mp
import pyttsx3
import threading
import time

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── TTS — runs in a background thread so video never freezes ─────────────────
_tts_lock   = threading.Lock()
_tts_engine = pyttsx3.init()
_tts_engine.setProperty('rate', 160)

def speak(text):
    """Fire-and-forget TTS in a daemon thread."""
    def _run():
        with _tts_lock:
            _tts_engine.say(text)
            _tts_engine.runAndWait()
    t = threading.Thread(target=_run, daemon=True)
    t.start()

# ── Gesture map ───────────────────────────────────────────────────────────────
MESSAGES = {
    0: "",
    1: "Hi",
    2: "Choop",
    3: "And ",
    4: "Teams",
    5: "poteee"
}

# ── MediaPipe Hand Landmarker ─────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

_base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
_opts = vision.HandLandmarkerOptions(
    base_options=_base,
    num_hands=1,
    min_hand_detection_confidence=0.6,   # slightly lower = faster
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5
)
landmarker = vision.HandLandmarker.create_from_options(_opts)

# ── Hand connection pairs for drawing ────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]
FINGERTIP_IDS = {4, 8, 12, 16, 20}

def draw_hand(frame, hand_lms, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 210, 255), 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        col = (0, 255, 80) if i in FINGERTIP_IDS else (255, 255, 255)
        cv2.circle(frame, pt, 6, col, -1, cv2.LINE_AA)

def count_fingers(lm):
    n = 0
    if lm[4].x < lm[3].x:           # thumb (mirrored)
        n += 1
    for tip, pip in ((8,6),(12,10),(16,14),(20,18)):
        if lm[tip].y < lm[pip].y:
            n += 1
    return n

# ── Camera ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # always grab latest frame
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("ERROR: Cannot open webcam.")
    exit(1)

DETECT_W, DETECT_H = 320, 240               # small size for MediaPipe inference

prev_message  = ""
frame_idx     = 0
last_result   = None                         # cache detection result

# FPS tracking
fps           = 0.0
fps_t0        = time.time()
fps_counter   = 0

print("Hand Gesture Translator — press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    # ── Run MediaPipe only on every 2nd frame ─────────────────────────────────
    if frame_idx % 2 == 0:
        small  = cv2.resize(frame, (DETECT_W, DETECT_H))
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        last_result = landmarker.detect(mp_img)
    frame_idx += 1

    # ── Process landmarks ─────────────────────────────────────────────────────
    finger_count = 0
    if last_result and last_result.hand_landmarks:
        for hand_lms in last_result.hand_landmarks:
            finger_count += count_fingers(hand_lms)
            # Scale landmarks back to full-res display frame
            scaled = type(hand_lms)(
                [type(lm)(x=lm.x * w / DETECT_W * (DETECT_W / w),
                           y=lm.y * h / DETECT_H * (DETECT_H / h),
                           z=lm.z)
                 for lm in hand_lms]
            ) if False else hand_lms          # coords are 0-1 normalised, no scaling needed
            draw_hand(frame, hand_lms, w, h)

    finger_count = min(finger_count, 5)
    message = MESSAGES.get(finger_count, "")

    if message and message != prev_message:
        speak(message)                        # non-blocking
        prev_message = message

    # ── FPS ───────────────────────────────────────────────────────────────────
    fps_counter += 1
    if fps_counter >= 15:
        fps       = fps_counter / (time.time() - fps_t0)
        fps_t0    = time.time()
        fps_counter = 0

    # ── HUD ───────────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 170), (10, 10, 10), -1)
    cv2.addWeighted(frame, 0.45, frame, 0.55, 0, frame)   # dim bar

    cv2.putText(frame, f"Fingers: {finger_count}", (25, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 220, 0), 3, cv2.LINE_AA)

    cv2.putText(frame, message or "---", (25, 148),
                cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 120), 4, cv2.LINE_AA)

    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 200, 255), 2, cv2.LINE_AA)

    cv2.putText(frame, "ESC = Quit", (w - 155, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)

    cv2.imshow("Hand Gesture Translator", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

landmarker.close()
cap.release()
cv2.destroyAllWindows()
print("Goodbye!")
