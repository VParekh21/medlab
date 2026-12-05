"""Video -> body landmarks per frame, with MediaPipe Pose (33 points) and OpenCV.

If more than one person is in view (a clinician walking alongside, as in the CDC demo), we lock onto the person who
starts seated (lowest hips) and then follow whoever is closest to where that person was in the previous frame.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.config import DATA

MODEL = DATA / "tug" / "pose_landmarker_full.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32)]


def ensure_model() -> Path:
    if not MODEL.exists():
        import requests

        MODEL.parent.mkdir(parents=True, exist_ok=True)
        MODEL.write_bytes(requests.get(MODEL_URL, timeout=120).content)
    return MODEL


def _landmarker(num_poses: int = 2):
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())), running_mode=vision.RunningMode.VIDEO,
                                        num_poses=num_poses, min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    return vision.PoseLandmarker.create_from_options(opts)


def track(path: str | Path, target_fps: float = 15.0, max_seconds: float = 90.0, progress=None) -> dict:
    """Returns landmarks (T, 33, 4: x, y, z, visibility; x/y in pixels), times (s), fps, frame size, and a few RGB keyframes."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / target_fps))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    lm = _landmarker()
    out, times, frames = [], [], {}
    prev = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i / src_fps > max_seconds:
            break
        if i % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / src_fps))
            cands = [np.array([[p.x * w, p.y * h, p.z * w, p.visibility or 0] for p in pose]) for pose in res.pose_landmarks]
            pick = None
            if cands:
                hips = [c[[23, 24], :2].mean(0) for c in cands]
                if prev is None:
                    from projects.tug.analyze import knee_angle  # the seated person has the most bent knees

                    pick = int(np.argmin([knee_angle(c[None])[0] for c in cands])) if len(cands) > 1 else 0
                else:
                    pick = int(np.argmin([np.linalg.norm(hp - prev) for hp in hips]))
                prev = hips[pick]
            out.append(cands[pick] if pick is not None else np.full((33, 4), np.nan))
            times.append(i / src_fps)
            frames[len(out) - 1] = cv2.resize(rgb, (w * 360 // h, 360)) if len(out) % 3 == 1 else None
            if progress and n_total:
                progress(min(i / n_total, 1.0))
        i += 1
    cap.release()
    lm.close()
    return {"landmarks": np.array(out), "t": np.array(times), "fps": src_fps / step, "size": (w, h),
            "frames": {k: v for k, v in frames.items() if v is not None}}


def draw(rgb: np.ndarray, pts: np.ndarray, scale: float, color=(15, 139, 141)) -> np.ndarray:
    img = rgb.copy()
    p = pts[:, :2] * scale
    for a, b in EDGES:
        if np.isfinite(p[[a, b]]).all() and pts[a, 3] > .3 and pts[b, 3] > .3:
            cv2.line(img, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), color, 3, cv2.LINE_AA)
    for k in range(11, 33):
        if np.isfinite(p[k]).all() and pts[k, 3] > .3:
            cv2.circle(img, tuple(int(v) for v in p[k]), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in p[k]), 4, color, 1, cv2.LINE_AA)
    return img
