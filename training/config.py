"""
Configuration for the gesture data collection tool.
All constants and settings are centralized here.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_CSV_PATH = os.path.join(DATA_DIR, "raw_samples.csv")
SESSION_INFO_PATH = os.path.join(DATA_DIR, "session_info.json")

GESTURE_MAP = {
    "1": "PINCH",
    "2": "OPEN_PALM",
    "3": "FIST",
    "4": "THUMB_UP",
    "5": "THUMB_DOWN",
    "6": "HANGLOOSE",
    "7": "POINTING",
    "8": "TWO",
    "9": "THREE",
    "0": "FOUR",
}

HAND_OPTIONS = ["ANY", "LEFT", "RIGHT"]

RECORDING_DURATION_SEC = 5.0
COUNTDOWN_SEC = 3
SAMPLE_FPS = 20

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
EXPECTED_LANDMARK_COUNT = 21

MAX_NUM_HANDS = 1
MODEL_COMPLEXITY = 1

CAMERA_INDEX = 2
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

FEATURE_DIM = 63
FEATURE_VERSION = "v1_normalized"

OVERLAY_FONT_SCALE = 0.55
OVERLAY_THICKNESS = 1
OVERLAY_COLOR_DEFAULT = (255, 255, 255)
OVERLAY_COLOR_RECORDING = (0, 0, 255)
OVERLAY_COLOR_COUNTDOWN = (0, 255, 255)
OVERLAY_COLOR_DETECTED = (0, 255, 0)
OVERLAY_COLOR_NOT_DETECTED = (0, 0, 255)
