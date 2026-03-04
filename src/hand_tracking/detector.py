"""
Hand-landmark detection powered by MediaPipe Hands.

Design principles
-----------------
* **Data-only** – ``HandDetector`` never draws on the frame.  It returns
  pure landmark data so that rendering is handled by a dedicated UI layer
  (or later by the OpenGL geometry engine).
* **Three coordinate systems** are exposed per landmark:

  1. **Pixel** ``(px, py)`` – integer coordinates in the frame's native
     resolution.  Useful for OpenCV drawing / hit-testing.
  2. **Normalised** ``(nx, ny, nz)`` – the raw $[0.0, 1.0]$ values
     produced by MediaPipe.
  3. **NDC** ``(gl_x, gl_y, gl_z)`` – remapped to $[-1.0, 1.0]$ for
     direct consumption by an OpenGL / PyOpenGL renderer.

* Fully type-hinted for easier downstream debugging.

Example
-------
    from src.hand_tracking.detector import HandDetector

    detector = HandDetector()
    landmarks = detector.find_hands(frame)
    for hand in landmarks:
        for lm in hand:
            print(lm)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional
from queue import Queue, Empty

import mediapipe as mp
import numpy as np

from src.utils.config import settings


                                                                      
                 
                                                                      

@dataclass(frozen=True, slots=True)
class Landmark:
    """A single hand landmark with multiple coordinate representations.

    Attributes
    ----------
    id : int
        MediaPipe landmark index (0-20).
    px : int
        Pixel x-coordinate in the frame.
    py : int
        Pixel y-coordinate in the frame.
    nx : float
        Normalised x returned by MediaPipe ($0.0$–$1.0$).
    ny : float
        Normalised y returned by MediaPipe ($0.0$–$1.0$).
    nz : float
        Normalised z returned by MediaPipe (depth, roughly same scale as x).
    gl_x : float
        OpenGL NDC x ($-1.0$–$1.0$, left→right).
    gl_y : float
        OpenGL NDC y ($-1.0$–$1.0$, bottom→top).
    gl_z : float
        OpenGL NDC z (mapped linearly from the normalised depth).
    """

    id: int
                       
    px: int
    py: int
                                             
    nx: float
    ny: float
    nz: float
                                    
    gl_x: float
    gl_y: float
    gl_z: float


                                                      
HandLandmarks = List[Landmark]


@dataclass(frozen=True, slots=True)
class DetectedHand:
    """A single detected hand with landmarks and handedness label.

    Attributes
    ----------
    landmarks : HandLandmarks
        The 21 landmarks of the hand.
    label : str
        ``"Left"`` or ``"Right"`` — from the **user's** perspective
        (assumes the input frame is already mirrored / selfie-view).
    score : float
        MediaPipe's confidence in the handedness classification (0–1).
    """
    landmarks: HandLandmarks
    label: str                         
    score: float                           


                                                                      
          
                                                                      

class HandDetector:
    """Wraps MediaPipe Hands and returns structured landmark data.

    The detector **never** mutates or draws on the input frame – it only
    returns data.  All rendering should be performed by the caller (e.g.
    ``run.py`` or a dedicated drawing utility).
    """

                                                               
    _mp_hands = mp.solutions.hands

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
    ) -> None:
        """
        Parameters
        ----------
        static_image_mode:
            If ``True``, detection runs on every frame (slower but more
            robust for non-video inputs).
        max_num_hands:
            Maximum number of hands to detect.
        min_detection_confidence:
            Minimum confidence for the initial detection.
            Defaults to ``settings.hand_confidence``.
        min_tracking_confidence:
            Minimum confidence for landmark tracking across frames.
            Defaults to ``settings.hand_confidence``.
        """
        det_conf: float = (
            min_detection_confidence
            if min_detection_confidence is not None
            else settings.hand_confidence
        )
        trk_conf: float = (
            min_tracking_confidence
            if min_tracking_confidence is not None
            else settings.hand_confidence
        )

        # MediaPipe Hands will automatically use GPU if available
        # The legacy API doesn't expose explicit GPU delegate configuration,
        # but MediaPipe will use GPU acceleration when possible
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=det_conf,
            min_tracking_confidence=trk_conf,
        )

                                                                          
                
                                                                          

    def find_hands(self, frame: np.ndarray) -> List[DetectedHand]:
        """Detect hands and return structured landmark + handedness data.

        Parameters
        ----------
        frame:
            A BGR image (NumPy array) as returned by OpenCV / ``WebcamStream``.

        Returns
        -------
        List[DetectedHand]
            A list where each element contains 21 ``Landmark`` objects
            *and* a handedness label (``"Left"``/``"Right"``).
            Returns an empty list when no hands are found.
        """
        h, w, _ = frame.shape

                                      
        rgb_frame: np.ndarray = frame[:, :, ::-1]                             
        results = self._hands.process(rgb_frame)

        all_hands: List[DetectedHand] = []

        if results.multi_hand_landmarks is None:
            return all_hands

        for i, hand_lms in enumerate(results.multi_hand_landmarks):
            hand: HandLandmarks = []
            for idx, lm in enumerate(hand_lms.landmark):
                                           
                px: int = int(min(lm.x * w, w - 1))
                py: int = int(min(lm.y * h, h - 1))

                                                                
                nx: float = lm.x
                ny: float = lm.y
                nz: float = lm.z

                                            
                                                         
                                                                       
                                                                           
                gl_x: float = lm.x * 2.0 - 1.0
                gl_y: float = -(lm.y * 2.0 - 1.0)                 
                gl_z: float = -lm.z                               

                hand.append(
                    Landmark(
                        id=idx,
                        px=px, py=py,
                        nx=nx, ny=ny, nz=nz,
                        gl_x=gl_x, gl_y=gl_y, gl_z=gl_z,
                    )
                )

                                              
            label: str = "Right"            
            score: float = 0.5
            if (
                results.multi_handedness is not None
                and i < len(results.multi_handedness)
            ):
                cls = results.multi_handedness[i].classification[0]
                label = cls.label                      
                score = cls.score

            all_hands.append(DetectedHand(landmarks=hand, label=label, score=score))

        return all_hands

                                                                          
                      
                                                                          

    @staticmethod
    def get_distance(p1: Landmark, p2: Landmark, use_pixel: bool = True) -> float:
        """Compute the Euclidean distance between two landmarks.

        Parameters
        ----------
        p1, p2:
            The two ``Landmark`` instances to measure.
        use_pixel:
            If ``True`` (default) the distance is calculated in **pixel**
            space ``(px, py)``.  Set to ``False`` to use the normalised
            coordinates ``(nx, ny, nz)`` instead.

        Returns
        -------
        float
            The straight-line distance.
        """
        if use_pixel:
            return math.hypot(p2.px - p1.px, p2.py - p1.py)
        return math.sqrt(
            (p2.nx - p1.nx) ** 2
            + (p2.ny - p1.ny) ** 2
            + (p2.nz - p1.nz) ** 2
        )

    @staticmethod
    def get_distance_gl(p1: Landmark, p2: Landmark) -> float:
        """Euclidean distance in OpenGL NDC space.

        Useful when feeding measurements directly into the 3-D renderer.
        """
        return math.sqrt(
            (p2.gl_x - p1.gl_x) ** 2
            + (p2.gl_y - p1.gl_y) ** 2
            + (p2.gl_z - p1.gl_z) ** 2
        )

                                                                          
             
                                                                          

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"HandDetector(max_hands={self._hands._max_num_hands if hasattr(self._hands, '_max_num_hands') else '?'})"
        )


                                                                          
                           
                                                                          

import threading


class TrackingThread:
    """Runs ``HandDetector.find_hands()`` in a background thread.

    The main loop feeds frames via :meth:`submit_frame` and retrieves
    the latest available landmarks via :meth:`get_latest_landmarks`
    without blocking.  This decouples the MediaPipe inference rate from
    the OpenGL render rate, allowing the renderer to hit 60+ FPS.

    Usage
    -----
    ::

        tracker = TrackingThread(detector)
        tracker.start()
        ...
        tracker.submit_frame(frame)
        hands = tracker.get_latest_landmarks()
        ...
        tracker.stop()
    """

    def __init__(self, detector: HandDetector) -> None:
        self._detector: HandDetector = detector

        # Use a queue for frame submission (thread-safe, non-blocking)
        # Max size 1 to ensure we only process the latest frame
        self._frame_queue: Queue = Queue(maxsize=1)
        
        # Use a lock only for reading the latest results (minimal contention)
        self._result_lock = threading.Lock()
        self._latest_hands: List[DetectedHand] = []

                 
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

                                                                          
               
                                                                          

    def start(self) -> None:
        """Spawn the background tracking thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._worker, name="TrackingThread", daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker to exit and wait for it to finish."""
        self._running = False
        # Put a sentinel value to wake the worker
        try:
            self._frame_queue.put_nowait(None)
        except:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

                                                                          
                                              
                                                                          

    def submit_frame(self, frame: np.ndarray) -> None:
        """Provide a new frame for the worker to process.

        Uses a queue with maxsize=1, so if the worker is busy, the old frame
        is automatically discarded (latest-wins policy). Non-blocking.
        """
        try:
            # Try to put the frame, but don't block if queue is full
            # This ensures we always process the latest frame
            if not self._frame_queue.full():
                self._frame_queue.put_nowait(frame)
            else:
                # Queue is full, replace the item
                try:
                    self._frame_queue.get_nowait()  # Remove old frame
                except Empty:
                    pass
                self._frame_queue.put_nowait(frame)
        except:
            pass  # Ignore queue errors (thread might be stopping)

    def get_latest_landmarks(self) -> List[DetectedHand]:
        """Return the most recent detected-hand results (non-blocking).

        Returns an empty list if no results are available yet.
        """
        with self._result_lock:
            # Return a copy to avoid race conditions
            return self._latest_hands.copy() if self._latest_hands else []

                                                                          
            
                                                                          

    def _worker(self) -> None:
        """Background loop: wait for a frame, run inference, store results."""
        while self._running:
            try:
                # Wait for a frame (blocks until one is available)
                frame = self._frame_queue.get(timeout=0.1)
                
                # None is a sentinel value to stop the thread
                if frame is None:
                    break
                
                # Run inference
                hands = self._detector.find_hands(frame)
                
                # Store results (minimal lock time)
                with self._result_lock:
                    self._latest_hands = hands
                    
            except Empty:
                # Timeout - check if we should continue
                continue
            except Exception:
                # Ignore errors and continue
                continue