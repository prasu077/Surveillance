import cv2
import time
import os
import numpy as np
from datetime import datetime
from PIL import Image
from collections import deque

from ultralytics import YOLO
from google import genai

# ====================================
# GEMINI CLIENT SETUP
# ====================================
try:
    client = genai.Client()
    print("✅ Gemini Connected")
except Exception as e:
    print("❌ Gemini Error:", e)
    client = None

# ====================================
# LOAD YOLO MODEL
# ====================================
model = YOLO("yolov8n.pt")

# ====================================
# CREATE OUTPUT FOLDERS
# ====================================
os.makedirs("logs", exist_ok=True)
os.makedirs("incidents", exist_ok=True)

# ====================================
# CONFIG  —  tweak these to reduce false alarms
# ====================================

# Loitering: person must be stationary for this many seconds
LOITER_SECONDS       = 45       # raised from 20 → fewer false positives

# How little movement (pixels) counts as "stationary"
MOVEMENT_THRESHOLD   = 15       # small drift ignored

# How many consecutive "stationary" frames before loiter clock starts
STATIONARY_FRAMES    = 10       # must be still for N frames in a row

# Crowd: how many people AND how long they stay together
CROWD_THRESHOLD      = 6        # raised from 5
CROWD_DURATION       = 8        # seconds crowd must persist before alert
CROWD_COOLDOWN       = 60       # seconds between crowd alerts

# Fall: bounding-box ratio AND must hold for several frames
FALL_RATIO           = 1.5      # raised from 1.3 (more horizontal = more certain)
FALL_CONFIRM_FRAMES  = 5        # must look "fallen" for N frames in a row

# Abandoned object: stationary for this long WITHOUT a person nearby
ABANDONED_SECONDS    = 25       # raised from 15
NEARBY_PIXEL_DIST    = 120      # pixels — if a person is this close, not abandoned

# Minimum YOLO confidence
MIN_CONF             = 0.55     # raised from 0.5

# Items considered suspicious when left unattended
SUSPICIOUS_ITEMS     = {"backpack", "handbag", "suitcase"}

# ====================================
# TRACKING STATE
# ====================================
person_entry_time    = {}   # track_id -> first seen time
last_positions       = {}   # track_id -> (cx, cy)
stationary_counter   = {}   # track_id -> consecutive stationary frame count
reported_loiterers   = set()

fall_frame_counter   = {}   # track_id -> consecutive fall-pose frames
reported_falls       = set()

abandoned_objects    = {}   # object_id -> first seen time
reported_objects     = set()

# Crowd persistence tracking
crowd_start_time     = None
last_crowd_alert     = 0

# ====================================
# SAVE INCIDENT LOG
# ====================================
def save_log(message: str):
    with open("logs/incident_log.txt", "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"{datetime.now()}\n")
        f.write(message + "\n")

# ====================================
# SAVE INCIDENT SCREENSHOT
# ====================================
def save_incident(frame, event_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"incidents/{event_name}_{timestamp}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Snapshot saved: {filename}")
    return filename

# ====================================
# GEMINI REPORT GENERATION
# ====================================
def generate_report(event_name: str, image_path: str = None) -> str:
    if client is None:
        return "Gemini unavailable — no report generated."

    prompt = f"""
You are an AI Security Officer monitoring a live CCTV feed.

A confirmed anomaly has been detected:
{event_name}

Generate a concise security report with EXACTLY these three fields:

Threat Level: (Low / Medium / High / Critical)
Observation: (what was detected and why it matters)
Recommended Action: (what security personnel should do)

Maximum 80 words total. Be specific and actionable.
"""
    try:
        if image_path and os.path.exists(image_path):
            image    = Image.open(image_path)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[image, prompt]
            )
        else:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
        return response.text
    except Exception as e:
        return f"Report generation failed: {e}"

# ====================================
# TRIGGER ALERT  (only called on confirmed anomaly)
# ====================================
def trigger_alert(frame, event_name: str, label: str):
    print(f"\n🚨 CONFIRMED ANOMALY: {event_name}")
    image_path = save_incident(frame, label)
    report     = generate_report(event_name, image_path)
    print(report)
    save_log(f"ANOMALY: {event_name}\n{report}")

# ====================================
# HELPER: Manhattan distance
# ====================================
def distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

# ====================================
# START WEBCAM
# ====================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not found. Exiting.")
    exit()

print("🟢 AI Surveillance Started — press Q to quit")
print("ℹ️  Alerts fire only on CONFIRMED anomalies (false-alarm filters active)\n")

# ====================================
# MAIN LOOP
# ====================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️  Frame read failed. Exiting.")
        break

    current_time   = time.time()
    person_count   = 0
    person_centers = []   # used by abandoned-object check

    results = model.track(frame, persist=True, verbose=False)[0]

    # ── Separate persons and suspicious objects ───────────────────
    persons = []
    objects = []

    for box in results.boxes:
        cls   = int(box.cls[0])
        label = model.names[cls]
        conf  = float(box.conf[0])

        if conf < MIN_CONF:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        w  = x2 - x1
        h  = y2 - y1

        if label == "person" and box.id is not None:
            persons.append({
                "track_id": int(box.id[0]),
                "box": (x1, y1, x2, y2),
                "center": (cx, cy),
                "w": w, "h": h
            })
        elif label in SUSPICIOUS_ITEMS:
            objects.append({
                "label": label,
                "box": (x1, y1, x2, y2),
                "center": (cx, cy)
            })

    # ────────────────────────────────────────────────────────────
    # 1. PERSON ANALYSIS
    # ────────────────────────────────────────────────────────────
    for p in persons:
        track_id         = p["track_id"]
        x1, y1, x2, y2  = p["box"]
        cx, cy           = p["center"]
        w, h             = p["w"], p["h"]

        person_count += 1
        person_centers.append((cx, cy))

        # always draw bounding box and ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # initialise tracking for new person
        if track_id not in person_entry_time:
            person_entry_time[track_id]  = current_time
            last_positions[track_id]     = (cx, cy)
            stationary_counter[track_id] = 0
            fall_frame_counter[track_id] = 0

        # ── Movement check ────────────────────────────────────
        old_cx, old_cy = last_positions[track_id]
        movement = abs(cx - old_cx) + abs(cy - old_cy)
        last_positions[track_id] = (cx, cy)

        # ── LOITERING  (requires N still frames + long duration) ─
        if movement <= MOVEMENT_THRESHOLD:
            stationary_counter[track_id] += 1
        else:
            # person moved → reset everything
            stationary_counter[track_id] = 0
            person_entry_time[track_id]  = current_time

        consecutive_still = stationary_counter[track_id]

        if consecutive_still >= STATIONARY_FRAMES:
            stay_time  = current_time - person_entry_time[track_id]
            label_text = f"Still {stay_time:.0f}s"
            color      = (0, 200, 255)

            if stay_time > LOITER_SECONDS and track_id not in reported_loiterers:
                reported_loiterers.add(track_id)
                label_text = "⚠ LOITERING"
                color      = (0, 0, 255)
                trigger_alert(
                    frame,
                    f"Loitering confirmed — Person ID {track_id} "
                    f"stationary for {stay_time:.0f}s",
                    "loitering"
                )
        else:
            label_text = "Walking"
            color      = (0, 255, 0)

        cv2.putText(frame, label_text, (x1, y1 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ── FALL DETECTION  (requires N consecutive fall-pose frames) ─
        if h > 0 and (w / h) > FALL_RATIO:
            fall_frame_counter[track_id] += 1
        else:
            fall_frame_counter[track_id] = 0   # upright again → reset

        if (
            fall_frame_counter[track_id] >= FALL_CONFIRM_FRAMES
            and track_id not in reported_falls
        ):
            reported_falls.add(track_id)
            cv2.putText(frame, "⚠ FALL DETECTED", (x1, y1 - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            trigger_alert(
                frame,
                f"Fall confirmed — Person ID {track_id} "
                f"horizontal for {FALL_CONFIRM_FRAMES}+ frames",
                "fall"
            )

    # ────────────────────────────────────────────────────────────
    # 2. ABANDONED OBJECT DETECTION
    #    Alert ONLY if no person is nearby (owner check)
    # ────────────────────────────────────────────────────────────
    for obj in objects:
        label            = obj["label"]
        x1, y1, x2, y2  = obj["box"]
        cx, cy           = obj["center"]
        object_id        = (label, cx // 50, cy // 50)

        if object_id not in abandoned_objects:
            abandoned_objects[object_id] = current_time

        time_stationary = current_time - abandoned_objects[object_id]

        person_nearby = any(
            distance((cx, cy), pc) < NEARBY_PIXEL_DIST
            for pc in person_centers
        )

        if person_nearby:
            abandoned_objects[object_id] = current_time   # reset while owner present
            color       = (0, 200, 0)
            status_text = f"{label} (owner nearby)"
        else:
            color       = (0, 165, 255)
            status_text = f"{label} unattended {time_stationary:.0f}s"

            if (
                time_stationary > ABANDONED_SECONDS
                and object_id not in reported_objects
            ):
                reported_objects.add(object_id)
                trigger_alert(
                    frame,
                    f"Abandoned {label} — unattended {time_stationary:.0f}s, "
                    f"no person nearby",
                    "abandoned_object"
                )

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, status_text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # ────────────────────────────────────────────────────────────
    # 3. CROWD DETECTION  (must persist for CROWD_DURATION seconds)
    # ────────────────────────────────────────────────────────────
    if person_count >= CROWD_THRESHOLD:
        if crowd_start_time is None:
            crowd_start_time = current_time

        crowd_duration = current_time - crowd_start_time

        cv2.putText(
            frame,
            f"Crowd: {person_count} people ({crowd_duration:.0f}s)",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2
        )

        if (
            crowd_duration >= CROWD_DURATION
            and current_time - last_crowd_alert > CROWD_COOLDOWN
        ):
            last_crowd_alert = current_time
            cv2.putText(frame, f"⚠ CROWD ALERT: {person_count} people",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            trigger_alert(
                frame,
                f"Crowd formation confirmed — {person_count} people "
                f"gathered for {crowd_duration:.0f}s",
                "crowd"
            )
    else:
        crowd_start_time = None   # reset when crowd disperses

    # ── HUD ──────────────────────────────────────────────────────
    cv2.putText(
        frame,
        f"People: {person_count}  |  {datetime.now().strftime('%H:%M:%S')}",
        (10, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
    )

    cv2.imshow("🔴 AI Surveillance Assistant", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("👋 Surveillance stopped by user.")
        break

# ====================================
# CLEANUP
# ====================================
cap.release()
cv2.destroyAllWindows()
print("✅ Done. Logs → /logs/   |   Snapshots → /incidents/")