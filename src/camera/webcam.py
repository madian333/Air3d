"""
Threaded webcam capture module.

A dedicated background thread continuously pulls frames from the capture
device so the main processing loop always receives the *most recent* frame
with effectively zero blocking delay.

Example:
    from src.camera.webcam import WebcamStream

    stream = WebcamStream().start()
    while True:
        grabbed, frame = stream.read()
        if not grabbed:
            break
        ...
    stream.stop()
"""

from __future__ import annotations

import threading
from typing import Tuple

import cv2
import numpy as np

from src.utils.config import settings


class WebcamStream:
    """
    Non-blocking webcam capture using a background reader thread.

    The thread runs an infinite loop that does nothing but call
    ``cap.read()`` and store the latest frame in ``self._frame``.
    The main thread calls ``read()`` to retrieve that frame without
    ever blocking on I/O.
    """

    def __init__(
        self,
        camera_index: int | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> None:
        """
        Parameters
        ----------
        camera_index:
            OpenCV capture-device index. Defaults to ``settings.camera_index``.
        frame_width:
            Requested capture width. Defaults to ``settings.frame_width``.
        frame_height:
            Requested capture height. Defaults to ``settings.frame_height``.
        """
        self._index: int = camera_index if camera_index is not None else settings.camera_index
        self._width: int = frame_width if frame_width is not None else settings.frame_width
        self._height: int = frame_height if frame_height is not None else settings.frame_height

        self._cap: cv2.VideoCapture | None = None
        self._grabbed: bool = False
        self._frame: np.ndarray = np.zeros((self._height, self._width, 3), dtype=np.uint8)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

                                                                          
                      
                                                                          

    def start(self) -> "WebcamStream":
        """
        Open the capture device and start the background reader thread.

        Returns *self* so the object can be constructed and started in a
        single expression::

            stream = WebcamStream().start()
        """
        if self._thread is not None and self._thread.is_alive():
            return self                   

        # Use DirectShow backend on Windows for better compatibility
        if hasattr(cv2, 'CAP_DSHOW'):
            self._cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(self._index)
            
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open capture device at index {self._index}. "
                "Check that the camera is connected and not in use."
            )

        # Set buffer size to 1 to minimize latency (critical for hand tracking)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                                                                               
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

                                                                        
                                               
        self._grabbed, frame = self._cap.read()
        if self._grabbed and frame is not None:
            with self._lock:
                self._frame = frame

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._reader,
            name="WebcamStream-reader",
            daemon=True,
        )
        self._thread.start()
        return self

    def read(self) -> Tuple[bool, np.ndarray]:
        """
        Return the most recently captured frame.

        Returns
        -------
        grabbed : bool
            ``True`` when a valid frame was retrieved from the device.
        frame : np.ndarray
            The latest BGR frame as a NumPy array.  A copy is returned so
            the caller can modify it freely without racing the reader thread.
        """
        with self._lock:
            return self._grabbed, self._frame.copy()

    def stop(self) -> None:
        """Signal the reader thread to stop and release the capture device."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

                                                                          
                         
                                                                          

    def get_frame_aspect_ratio(self) -> float:
        """
        Return the aspect ratio (width / height) of the actual captured frames.

        Uses the true frame dimensions reported by the VideoCapture backend
        rather than the requested resolution, so it remains accurate even
        when the driver ignores the requested size.

        Returns
        -------
        float
            Width divided by height (e.g. ``1.7778`` for 16:9).

        Raises
        ------
        RuntimeError
            If called before ``start()``.
        """
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError(
                "Stream is not running. Call start() before get_frame_aspect_ratio()."
            )
        actual_width = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if actual_height == 0:
            raise ValueError("Reported frame height is zero; cannot compute aspect ratio.")
        return actual_width / actual_height

    @property
    def is_running(self) -> bool:
        """``True`` while the background reader thread is alive."""
        return self._thread is not None and self._thread.is_alive()

                                                                          
              
                                                                          

    def _reader(self) -> None:
        """Background thread target: pull frames as fast as the device allows."""
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                break
            grabbed, frame = self._cap.read()
            if frame is not None:
                with self._lock:
                    self._grabbed = grabbed
                    self._frame = frame

                                                                          
                             
                                                                          

    def __enter__(self) -> "WebcamStream":
        return self.start()

    def __exit__(self, *_) -> None:
        self.stop()

    def __repr__(self) -> str:
        state = "running" if self.is_running else "stopped"
        return (
            f"WebcamStream(index={self._index}, "
            f"width={self._width}, height={self._height}, state={state!r})"
        )