"""
gesture_data_collector.py
=========================
Standalone tool for recording hand-gesture landmark data.

Usage:
    python gesture_data_collector.py

Controls (shown on-screen):
    0-9   Select gesture
    H     Toggle hand filter (ANY / LEFT / RIGHT)
    R     Start recording (3-s countdown → 5-s capture)
    Q     Quit

Outputs:
    data/raw_samples.csv      — labelled feature rows
    data/session_info.json    — session metadata
"""

from __future__ import annotations

import sys
import time
from enum import Enum, auto

import cv2
import mediapipe as mp

from config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    COUNTDOWN_SEC,
    GESTURE_MAP,
    HAND_OPTIONS,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MODEL_COMPLEXITY,
    OVERLAY_COLOR_COUNTDOWN,
    OVERLAY_COLOR_DEFAULT,
    OVERLAY_COLOR_DETECTED,
    OVERLAY_COLOR_NOT_DETECTED,
    OVERLAY_COLOR_RECORDING,
    OVERLAY_FONT_SCALE,
    OVERLAY_THICKNESS,
    RECORDING_DURATION_SEC,
    SAMPLE_FPS,
)
from dataset_writer import DatasetWriter
from feature_extractor import extract_features

class AppState(Enum):
    IDLE = auto()
    COUNTDOWN = auto()
    RECORDING = auto()

def _put(frame, text: str, pos: tuple, color=OVERLAY_COLOR_DEFAULT):
    """Convenience wrapper around cv2.putText."""
    cv2.putText(
        frame, text, pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        OVERLAY_FONT_SCALE,
        color,
        OVERLAY_THICKNESS,
        cv2.LINE_AA,
    )

def draw_overlay(
    frame,
    user_id: str,
    gesture_label: str,
    hand_filter: str,
    counts: dict,
    state: AppState,
    hand_detected: bool,
    detected_hand_label: str,
    countdown_remaining: float = 0.0,
    recording_remaining: float = 0.0,
    session_samples: int = 0,
):
    """Draw the full HUD on top of the camera frame."""
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 195), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = 22
    _put(frame, f"User: {user_id}", (10, y))

    y += 24
    _put(frame, f"Gesture: {gesture_label}", (10, y))

    y += 24
    _put(frame, f"Hand filter: {hand_filter}  (H to toggle)", (10, y))

    y += 24
    hand_color = OVERLAY_COLOR_DETECTED if hand_detected else OVERLAY_COLOR_NOT_DETECTED
    hand_text = f"DETECTED ({detected_hand_label})" if hand_detected else "NOT DETECTED"
    _put(frame, f"Hand: {hand_text}", (10, y), hand_color)

    y += 24
    if state == AppState.IDLE:
        _put(frame, "Status: IDLE  (press R to record)", (10, y))
    elif state == AppState.COUNTDOWN:
        _put(frame, f"Status: GET READY  {countdown_remaining:.1f}s", (10, y), OVERLAY_COLOR_COUNTDOWN)
    elif state == AppState.RECORDING:
        _put(frame, f"Status: RECORDING  {recording_remaining:.1f}s left", (10, y), OVERLAY_COLOR_RECORDING)

    y += 24
    _put(frame, f"Session samples: {session_samples}", (10, y))

    rx = w - 220
    ry = 22
    _put(frame, "-- Sample Counts --", (rx, ry))
    for label in GESTURE_MAP.values():
        ry += 20
        c = counts.get(label, 0)
        _put(frame, f"  {label}: {c}", (rx, ry))

    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.55, frame, 0.45, 0, frame)
    controls = "Keys: 0-9=gesture  H=hand  R=record  Q=quit"
    _put(frame, controls, (10, h - 18))

    if state == AppState.COUNTDOWN:
        big = str(int(countdown_remaining) + 1)
        text_size = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 4, 6)[0]
        cx = (w - text_size[0]) // 2
        cy = (h + text_size[1]) // 2
        cv2.putText(frame, big, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 4, OVERLAY_COLOR_COUNTDOWN, 6, cv2.LINE_AA)

    if state == AppState.RECORDING:
        text_size = cv2.getTextSize("REC", cv2.FONT_HERSHEY_SIMPLEX, 2, 4)[0]
        cx = (w - text_size[0]) // 2
        cy = (h + text_size[1]) // 2 + 60
        cv2.putText(frame, "REC", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 2, OVERLAY_COLOR_RECORDING, 4, cv2.LINE_AA)
        if int(time.time() * 3) % 2 == 0:
            cv2.circle(frame, (cx - 30, cy - 12), 12, OVERLAY_COLOR_RECORDING, -1)

def main() -> None:
    user_id = input("Enter your User ID: ").strip()
    if not user_id:
        print("User ID cannot be empty.")
        sys.exit(1)

    writer = DatasetWriter(user_id)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_NUM_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )

    state = AppState.IDLE
    current_gesture = list(GESTURE_MAP.values())[0]
    hand_filter_idx = 0
    countdown_start: float = 0.0
    recording_start: float = 0.0
    sample_interval: float = 1.0 / SAMPLE_FPS
    last_sample_time: float = 0.0
    burst_count: int = 0

    print("\n=== Gesture Data Collector ===")
    print(f"User: {user_id}")
    print("Keys: 0-9=gesture  H=hand filter  R=record  Q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        hand_detected = False
        detection_score = 0.0
        hand_landmarks = None
        detected_hand_label = ""

        if results.multi_hand_landmarks and results.multi_handedness:
            mp_drawing.draw_landmarks(
                frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS
            )

            raw_label = results.multi_handedness[0].classification[0].label
            detected_hand_label = "Left" if raw_label == "Right" else "Right"
            detection_score = results.multi_handedness[0].classification[0].score

            hand_filter = HAND_OPTIONS[hand_filter_idx]
            hand_ok = (
                hand_filter == "ANY"
                or (hand_filter == "LEFT" and detected_hand_label == "Left")
                or (hand_filter == "RIGHT" and detected_hand_label == "Right")
            )

            if hand_ok:
                hand_landmarks = results.multi_hand_landmarks[0]
                hand_detected = True

        now = time.time()

        if state == AppState.COUNTDOWN:
            elapsed = now - countdown_start
            countdown_remaining = max(0.0, COUNTDOWN_SEC - elapsed)
            if elapsed >= COUNTDOWN_SEC:
                state = AppState.RECORDING
                recording_start = now
                last_sample_time = 0.0
                burst_count = 0
                print(f"  >> Recording '{current_gesture}' …")
        elif state == AppState.RECORDING:
            elapsed = now - recording_start
            recording_remaining = max(0.0, RECORDING_DURATION_SEC - elapsed)

            if hand_detected and (now - last_sample_time) >= sample_interval:
                features = extract_features(hand_landmarks, detection_score)
                if features is not None:
                    writer.write_sample(current_gesture, detected_hand_label, features)
                    burst_count += 1
                last_sample_time = now

            if elapsed >= RECORDING_DURATION_SEC:
                state = AppState.IDLE
                print(f"  >> Done. Captured {burst_count} samples for '{current_gesture}'.")
        else:
            countdown_remaining = 0.0
            recording_remaining = 0.0

        draw_overlay(
            frame,
            user_id=user_id,
            gesture_label=current_gesture,
            hand_filter=HAND_OPTIONS[hand_filter_idx],
            counts=writer.get_counts(),
            state=state,
            hand_detected=hand_detected,
            detected_hand_label=detected_hand_label if detected_hand_label else "-",
            countdown_remaining=countdown_remaining if state == AppState.COUNTDOWN else 0.0,
            recording_remaining=recording_remaining if state == AppState.RECORDING else 0.0,
            session_samples=writer.total_samples(),
        )

        cv2.imshow("Gesture Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            break

        if state == AppState.IDLE:
            ch = chr(key) if 0 < key < 128 else ""
            if ch in GESTURE_MAP:
                current_gesture = GESTURE_MAP[ch]
                print(f"  Selected gesture: {current_gesture}")

            if ch.lower() == "h":
                hand_filter_idx = (hand_filter_idx + 1) % len(HAND_OPTIONS)
                print(f"  Hand filter: {HAND_OPTIONS[hand_filter_idx]}")

            if ch.lower() == "r":
                if current_gesture:
                    state = AppState.COUNTDOWN
                    countdown_start = time.time()
                    hf = HAND_OPTIONS[hand_filter_idx]
                    print(f"  Countdown for '{current_gesture}' (hand: {hf}) …")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    print("\n=== Session Summary ===")
    for label, count in writer.get_counts().items():
        print(f"  {label}: {count} samples")
    print(f"  TOTAL: {writer.total_samples()} samples")
    print("Goodbye!")

if __name__ == "__main__":
    main()
