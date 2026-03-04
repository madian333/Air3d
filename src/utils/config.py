"""
Application configuration loaded from a .env file via pydantic-settings.

Supported variables (all optional – sensible defaults are provided):
    CAMERA_INDEX    int   Index of the capture device (default: 0)
    FRAME_WIDTH     int   Desired capture width in pixels  (default: 1280)
    FRAME_HEIGHT    int   Desired capture height in pixels (default: 720)
    HAND_CONFIDENCE float Min detection/tracking confidence for MediaPipe (default: 0.7)

Usage:
    from src.utils.config import settings
    print(settings.camera_index)
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

                                                                            
                               
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _PROJECT_ROOT / ".env"


class AppSettings(BaseSettings):
    """Centralised, validated application settings."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

                                                                          
            
                                                                          
    camera_index: Annotated[int, Field(ge=0)] = Field(
        default=2,  
        description="OpenCV capture device index.",
    )
    frame_width: Annotated[int, Field(gt=0)] = Field(
        default=1280,
        description="Desired capture frame width in pixels.",
    )
    frame_height: Annotated[int, Field(gt=0)] = Field(
        default=720,
        description="Desired capture frame height in pixels.",
    )

                                                                          
                   
                                                                          
    hand_confidence: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.7,
        description=(
            "Minimum confidence threshold used for both hand detection "
            "and landmark tracking (MediaPipe Hands)."
        ),
    )

                                                                          
                
                                                                          
    @field_validator("hand_confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, v: float) -> float:
        """Accept string values coming directly from env vars."""
        value = float(v)
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"HAND_CONFIDENCE must be between 0.0 and 1.0, got {value}"
            )
        return value


                                                  
settings = AppSettings()