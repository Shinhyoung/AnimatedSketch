"""MediaPipe BlazePose 3D를 사용해 비디오에서 3D 포즈 시퀀스를 추출.

BlazePose는 단일 단계로 33개의 3D 키포인트(world landmarks, 미터 단위)를
직접 출력한다. 라이선스는 Apache 2.0 (상업 사용 가능).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
except Exception as e:  # pragma: no cover
    cv2 = None
    logger.warning(f"opencv-python import 실패: {e}")

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except Exception as e:  # pragma: no cover
    mp = None
    _MP_AVAILABLE = False
    logger.warning(f"mediapipe import 실패: {e}")


# BlazePose는 33개 랜드마크. 모자란 프레임은 NaN으로 채워 후처리 단계에서 보간.
NUM_LANDMARKS = 33


def _ensure_deps() -> None:
    if cv2 is None:
        raise RuntimeError("opencv-python 이 설치되어 있지 않습니다.")
    if not _MP_AVAILABLE:
        raise RuntimeError(
            "mediapipe 가 설치되어 있지 않습니다. `pip install mediapipe` 실행 후 재시도하세요."
        )


def _interpolate_nans(arr: np.ndarray) -> np.ndarray:
    """(T, J, 3) 시퀀스에서 NaN 프레임을 선형 보간."""
    out = arr.copy()
    T, J, _ = out.shape
    for j in range(J):
        for k in range(3):
            col = out[:, j, k]
            mask = np.isnan(col)
            if not mask.any():
                continue
            if mask.all():
                # 전부 NaN이면 0으로
                out[:, j, k] = 0.0
                continue
            idx = np.arange(T)
            valid = ~mask
            col[mask] = np.interp(idx[mask], idx[valid], col[valid])
            out[:, j, k] = col
    return out


def extract_pose_sequence(
    video_path: str,
    *,
    model_complexity: int = 2,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[np.ndarray, float]:
    """비디오에서 MediaPipe BlazePose 3D world landmarks 시퀀스를 추출.

    Returns
    -------
    pose_sequence : np.ndarray, shape (T, 33, 3)
        world landmarks (미터 단위). MediaPipe 좌표계:
        +X = subject's left, +Y = down, +Z = away from camera.
    fps : float
        원본 비디오 fps.
    """
    _ensure_deps()

    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"비디오 파일 없음: {p}")

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"비디오 열기 실패: {p}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    logger.info(
        f"비디오 분석 시작: {p.name} ({total_frames} frames @ {fps:.2f}fps)"
    )

    pose_module = mp.solutions.pose
    pose = pose_module.Pose(
        static_image_mode=False,
        model_complexity=int(model_complexity),
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=float(min_detection_confidence),
        min_tracking_confidence=float(min_tracking_confidence),
    )

    sequence: list[np.ndarray] = []
    frame_idx = 0
    detected_frames = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            res = pose.process(frame_rgb)

            if res.pose_world_landmarks is not None:
                lms = res.pose_world_landmarks.landmark
                arr = np.array(
                    [[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float64
                )
                if arr.shape[0] != NUM_LANDMARKS:
                    arr = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float64)
                else:
                    detected_frames += 1
            else:
                arr = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float64)
            sequence.append(arr)

            frame_idx += 1
            if progress_callback is not None and (frame_idx % 5 == 0):
                progress_callback(frame_idx, total_frames)
    finally:
        pose.close()
        cap.release()

    if frame_idx == 0:
        raise RuntimeError("비디오에서 프레임을 한 장도 읽지 못했습니다.")
    if detected_frames == 0:
        raise RuntimeError(
            "비디오에서 사람을 한 명도 검출하지 못했습니다. 인물이 명확히 "
            "보이는 영상인지, 카메라 각도가 적절한지 확인하세요."
        )

    seq = np.stack(sequence, axis=0)
    seq = _interpolate_nans(seq)
    logger.info(
        f"포즈 시퀀스 완료: T={seq.shape[0]}, 검출률="
        f"{detected_frames}/{frame_idx} ({100.0*detected_frames/frame_idx:.1f}%)"
    )
    return seq, float(fps)
