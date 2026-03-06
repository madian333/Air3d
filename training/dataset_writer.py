"""
Dataset writer — handles CSV persistence and session metadata.

Responsibilities:
    • Create / append to raw_samples.csv
    • Write session_info.json at startup
    • Track per-gesture sample counts for live display
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

from config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    DATA_DIR,
    FEATURE_VERSION,
    GESTURE_MAP,
    RAW_CSV_PATH,
    SAMPLE_FPS,
    SESSION_INFO_PATH,
)
from feature_extractor import feature_column_names

class DatasetWriter:
    """Manages all dataset I/O."""

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self._ensure_data_dir()
        self._header = ["user_id", "hand", "gesture_label"] + feature_column_names()
        self._ensure_csv_header()
        self._counts: Dict[str, int] = defaultdict(int)
        self._load_existing_counts()
        self._write_session_metadata()

    def write_sample(self, gesture_label: str, hand: str, features: List[float]) -> None:
        """Append one sample row to the CSV."""
        row = [self.user_id, hand, gesture_label] + [f"{v:.6f}" for v in features]
        with open(RAW_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)
        self._counts[gesture_label] += 1

    def get_counts(self) -> Dict[str, int]:
        """Return {gesture_label: count} for the current user."""
        return dict(self._counts)

    def total_samples(self) -> int:
        return sum(self._counts.values())

    def _ensure_data_dir(self) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)

    def _ensure_csv_header(self) -> None:
        """Write header row if the CSV doesn't exist or is empty."""
        needs_header = (
            not os.path.isfile(RAW_CSV_PATH)
            or os.path.getsize(RAW_CSV_PATH) == 0
        )
        if needs_header:
            with open(RAW_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self._header)

    def _load_existing_counts(self) -> None:
        """Scan existing CSV so counts reflect prior sessions for this user."""
        if not os.path.isfile(RAW_CSV_PATH):
            return
        with open(RAW_CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 3 and row[0] == self.user_id:
                    self._counts[row[2]] += 1

    def _write_session_metadata(self) -> None:
        """Persist session-level info for reproducibility."""
        meta = {
            "session_start": datetime.now().isoformat(),
            "user_id": self.user_id,
            "camera_resolution": f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
            "sample_fps": SAMPLE_FPS,
            "gesture_labels": list(GESTURE_MAP.values()),
            "feature_version": FEATURE_VERSION,
            "feature_columns": feature_column_names(),
        }
        with open(SESSION_INFO_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
