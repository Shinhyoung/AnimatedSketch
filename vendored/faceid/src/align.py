"""5-포인트 랜드마크 기반 얼굴 정렬 모듈."""
from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ArcFace 표준 정렬 좌표 (112x112 기준)
_ARCFACE_REFERENCE_5PT = np.array(
    [
        [38.2946, 51.6963],   # 왼쪽 눈
        [73.5318, 51.5014],   # 오른쪽 눈
        [56.0252, 71.7366],   # 코
        [41.5493, 92.3655],   # 왼쪽 입꼬리
        [70.7299, 92.2041],   # 오른쪽 입꼬리
    ],
    dtype=np.float32,
)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_size: int = 112,
) -> np.ndarray:
    """5-포인트 랜드마크로 얼굴을 정렬한다.

    Args:
        image: 원본 BGR 이미지.
        landmarks: (5, 2) 형태의 5-포인트 랜드마크. 순서는
            [left_eye, right_eye, nose, left_mouth, right_mouth].
        output_size: 출력 정사각형 한 변의 길이 (기본 112).

    Returns:
        정렬된 (output_size, output_size, 3) BGR 이미지.
    """
    if landmarks.shape != (5, 2):
        raise ValueError(
            f"랜드마크는 (5, 2) 형태여야 합니다. 받은 형태: {landmarks.shape}"
        )

    src = landmarks.astype(np.float32)
    dst = _ARCFACE_REFERENCE_5PT.copy()
    if output_size != 112:
        scale = output_size / 112.0
        dst *= scale

    matrix, _ = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.LMEDS,
    )
    if matrix is None:
        logger.warning("Affine 추정 실패 — 원본 crop 폴백")
        return cv2.resize(image, (output_size, output_size))

    aligned = cv2.warpAffine(
        image,
        matrix,
        (output_size, output_size),
        borderValue=(0, 0, 0),
        flags=cv2.INTER_LINEAR,
    )
    return aligned
