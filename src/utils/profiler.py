"""
Performance monitor — per-subsystem timing, live graph overlay, and FPS warnings.

Tracks three pipeline stages per frame:

* **Webcam latency** — time between ``stream.read()`` and the frame reaching
  the rendering pipeline.
* **Inference time** — MediaPipe ``find_hands()`` duration.
* **Render time** — OpenGL draw-call batch duration (``draw_background`` +
  ``render_mesh`` × N + ``end_frame``).

Live graph
----------
``draw_graph(frame)`` paints a 200×100 px translucent line-graph in the
**top-right** corner of the webcam feed using OpenCV drawing primitives.
Three colour-coded lines (green = webcam, blue = inference, red = render)
scroll leftward as new samples arrive.

FPS drop warning
----------------
If the measured FPS stays below 24 for more than 3 consecutive seconds,
a one-line warning is printed to ``stdout`` (throttled to one message per
episode).

Example
-------
    from src.utils.profiler import PerformanceMonitor

    perf = PerformanceMonitor()
    while True:
        perf.begin_webcam()
        frame = stream.read()
        perf.end_webcam()

        perf.begin_inference()
        hands = detector.find_hands(frame)
        perf.end_inference()

        perf.begin_render()
        renderer.draw(...)
        renderer.end_frame()
        perf.end_render()

        perf.tick(dt)               # updates FPS tracker
        perf.draw_graph(frame)      # OpenCV overlay
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Tuple

import cv2
import numpy as np


                                                                          
           
                                                                          

                           
_GRAPH_W: int = 220
_GRAPH_H: int = 90
_GRAPH_MARGIN: int = 10

                                                                 
_HISTORY_LEN: int = 100

                                    
_FPS_WARN_THRESHOLD: float = 24.0
_FPS_WARN_DURATION: float = 3.0            

                          
_CLR_WEBCAM: Tuple[int, int, int] = (0, 220, 0)            
_CLR_INFER: Tuple[int, int, int] = (220, 140, 0)               
_CLR_RENDER: Tuple[int, int, int] = (0, 0, 220)           
_CLR_BG: Tuple[int, int, int] = (30, 30, 30)
_CLR_GRID: Tuple[int, int, int] = (60, 60, 60)
_CLR_TEXT: Tuple[int, int, int] = (200, 200, 200)
_CLR_WARN: Tuple[int, int, int] = (0, 0, 255)


class PerformanceMonitor:
    """Tracks per-subsystem frame timings and renders a live graph overlay."""

    def __init__(self, history_len: int = _HISTORY_LEN) -> None:
        self._history_len: int = history_len

                                               
        self.webcam_ms: Deque[float] = deque(maxlen=history_len)
        self.inference_ms: Deque[float] = deque(maxlen=history_len)
        self.render_ms: Deque[float] = deque(maxlen=history_len)
        self.overlay_ms: Deque[float] = deque(maxlen=history_len)

                                                              
        self._t_webcam: float = 0.0
        self._t_inference: float = 0.0
        self._t_render: float = 0.0
        self._t_overlay: float = 0.0

        # Periodic summary counter
        self._frame_count: int = 0
        self._summary_interval: int = 200

        # Graph update throttle: only re-draw the overlay image every N frames
        self._graph_update_interval: int = 3
        self._graph_frame_counter: int = 0

                           
        self._low_fps_start: float = 0.0
        self._low_fps_warned: bool = False

                                                                       
        self._overlay: np.ndarray = np.zeros(
            (_GRAPH_H + 30, _GRAPH_W, 3), dtype=np.uint8,
        )

                                                                          
                                                      
                                                                          

    def begin_webcam(self) -> None:
        self._t_webcam = time.perf_counter()

    def end_webcam(self) -> None:
        elapsed = (time.perf_counter() - self._t_webcam) * 1000.0
        self.webcam_ms.append(elapsed)

    def begin_inference(self) -> None:
        self._t_inference = time.perf_counter()

    def end_inference(self) -> None:
        elapsed = (time.perf_counter() - self._t_inference) * 1000.0
        self.inference_ms.append(elapsed)

    def begin_render(self) -> None:
        self._t_render = time.perf_counter()

    def end_render(self) -> None:
        elapsed = (time.perf_counter() - self._t_render) * 1000.0
        self.render_ms.append(elapsed)

    def begin_overlay(self) -> None:
        self._t_overlay = time.perf_counter()

    def end_overlay(self) -> None:
        elapsed = (time.perf_counter() - self._t_overlay) * 1000.0
        self.overlay_ms.append(elapsed)

                                                                          
                    
                                                                          

    def tick(self, dt: float) -> None:
        """Call once per frame with the frame delta-time in **seconds**.

        Prints a console warning when FPS < 24 for > 3 s.
        Also prints a periodic summary every 200 frames.
        """
        fps: float = 1.0 / dt if dt > 0 else 999.0
        now: float = time.perf_counter()

        # Periodic performance summary
        self._frame_count += 1
        if self._frame_count % self._summary_interval == 0:
            avg_cam = sum(self.webcam_ms) / max(1, len(self.webcam_ms))
            avg_inf = sum(self.inference_ms) / max(1, len(self.inference_ms))
            avg_ovl = sum(self.overlay_ms) / max(1, len(self.overlay_ms))
            avg_rnd = sum(self.render_ms) / max(1, len(self.render_ms))
            total = avg_cam + avg_inf + avg_ovl + avg_rnd
            print(
                f"[Perf] FPS={fps:.1f}  "
                f"Cam={avg_cam:.1f}ms  Inf={avg_inf:.1f}ms  "
                f"Ovl={avg_ovl:.1f}ms  Rnd={avg_rnd:.1f}ms  "
                f"Total={total:.1f}ms"
            )

        if fps < _FPS_WARN_THRESHOLD:
            if self._low_fps_start == 0.0:
                self._low_fps_start = now
            elif now - self._low_fps_start >= _FPS_WARN_DURATION:
                if not self._low_fps_warned:
                    print(
                        f"[PerformanceMonitor] ⚠  FPS has been below "
                        f"{_FPS_WARN_THRESHOLD:.0f} for "
                        f"{_FPS_WARN_DURATION:.0f}+ seconds  "
                        f"(current: {fps:.1f})"
                    )
                    self._low_fps_warned = True
        else:
                                           
            self._low_fps_start = 0.0
            self._low_fps_warned = False

                                                                          
                                  
                                                                          

    @property
    def last_webcam_ms(self) -> float:
        return self.webcam_ms[-1] if self.webcam_ms else 0.0

    @property
    def last_inference_ms(self) -> float:
        return self.inference_ms[-1] if self.inference_ms else 0.0

    @property
    def last_render_ms(self) -> float:
        return self.render_ms[-1] if self.render_ms else 0.0

    @property
    def last_overlay_ms(self) -> float:
        return self.overlay_ms[-1] if self.overlay_ms else 0.0

                                                                          
                          
                                                                          

    def draw_graph(self, frame: np.ndarray) -> None:
        """Paint a live timing graph in the **top-right** corner of *frame*.

        The internal overlay image is only re-rendered every few frames to
        save CPU time; the cached image is composited on every call.

        Parameters
        ----------
        frame :
            BGR ``uint8`` webcam image (modified in-place).
        """
        h, w = frame.shape[:2]

        # Only re-draw the overlay content every N frames
        self._graph_frame_counter += 1
        if self._graph_frame_counter >= self._graph_update_interval:
            self._graph_frame_counter = 0
            self._redraw_graph_overlay()

                                                                      
        oh, ow = self._overlay.shape[:2]
        x1 = w - ow - _GRAPH_MARGIN
        y1 = _GRAPH_MARGIN
        x2 = x1 + ow
        y2 = y1 + oh

        if x1 >= 0 and y2 <= h:
            roi = frame[y1:y2, x1:x2]
            cv2.addWeighted(roi, 0.35, self._overlay, 0.65, 0, dst=roi)

    def _redraw_graph_overlay(self) -> None:
        """Re-render the profiler graph into the internal overlay buffer."""
        overlay = self._overlay
        overlay[:] = _CLR_BG

        gw, gh = _GRAPH_W, _GRAPH_H

                                                 
        max_ms: float = max(
            max(self.webcam_ms, default=1.0),
            max(self.inference_ms, default=1.0),
            max(self.render_ms, default=1.0),
            5.0,
        )
                                                  
        y_ceil: float = max(5.0, float(int(max_ms / 5.0 + 1) * 5))

        for grid_ms in range(0, int(y_ceil) + 1, 5):
            gy = gh - int(grid_ms / y_ceil * gh)
            if 0 <= gy <= gh:
                cv2.line(overlay, (0, gy), (gw, gy), _CLR_GRID, 1)

                                             
        for series, colour in (
            (self.webcam_ms, _CLR_WEBCAM),
            (self.inference_ms, _CLR_INFER),
            (self.render_ms, _CLR_RENDER),
        ):
            if len(series) < 2:
                continue
            pts = []
            n = len(series)
            for i, val in enumerate(series):
                x = int(i / max(n - 1, 1) * (gw - 1))
                y = gh - int(min(val / y_ceil, 1.0) * (gh - 1)) - 1
                pts.append((x, y))
            cv2.polylines(
                overlay, [np.array(pts, dtype=np.int32)],
                isClosed=False, color=colour, thickness=1, lineType=cv2.LINE_AA,
            )

                                     
        row_y = gh + 12
        cv2.putText(overlay, f"Cam {self.last_webcam_ms:.1f}ms",
                     (4, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                     _CLR_WEBCAM, 1, cv2.LINE_AA)
        cv2.putText(overlay, f"Inf {self.last_inference_ms:.1f}ms",
                     (78, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                     _CLR_INFER, 1, cv2.LINE_AA)
        cv2.putText(overlay, f"Rnd {self.last_render_ms:.1f}ms",
                     (152, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                     _CLR_RENDER, 1, cv2.LINE_AA)

                      
        cv2.putText(overlay, f"{y_ceil:.0f}ms",
                     (gw - 38, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.30,
                     _CLR_TEXT, 1, cv2.LINE_AA)

                                                                          
                    
                                                                          

    def __repr__(self) -> str:
        return (
            f"PerformanceMonitor("
            f"cam={self.last_webcam_ms:.1f}ms, "
            f"inf={self.last_inference_ms:.1f}ms, "
            f"rnd={self.last_render_ms:.1f}ms)"
        )
