"""유틸리티 함수 모음."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """두 임베딩 벡터 간의 코사인 유사도를 반환한다.

    Args:
        a: 첫 번째 벡터 (이미 L2 정규화되어 있으면 더 빠름).
        b: 두 번째 벡터.

    Returns:
        코사인 유사도(-1 ~ 1).
    """
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """벡터를 L2 정규화한다."""
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v) + eps
    return (v / norm).astype(np.float32)


def preprocess_for_adaface(
    face_bgr_112: np.ndarray, color_order: str = "BGR"
) -> np.ndarray:
    """AdaFace 입력에 맞게 전처리한다.

    Args:
        face_bgr_112: 112x112 BGR 이미지.
        color_order: 모델이 학습한 채널 순서. "BGR"(원본 AdaFace) 또는 "RGB"(CVLFace).

    Returns:
        (1, 3, 112, 112) float32 텐서. 범위 [-1, 1].
    """
    if face_bgr_112.shape[:2] != (112, 112):
        raise ValueError(
            f"AdaFace 입력은 112x112여야 합니다. 받은 크기: {face_bgr_112.shape}"
        )

    img = face_bgr_112.astype(np.float32)
    if color_order.upper() == "RGB":
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32)

    img = (img / 255.0 - 0.5) / 0.5
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)


def load_config(path: str | Path) -> dict:
    """config.yaml을 로드한다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bgr_to_qpixmap(bgr_image: np.ndarray, target_size: Optional[Tuple[int, int]] = None):
    """OpenCV BGR ndarray를 QPixmap으로 변환한다.

    PyQt6 임포트는 함수 내부에서 수행하여 헤드리스 환경에서도 utils 모듈만 단독으로
    임포트 가능하도록 한다.

    Args:
        bgr_image: HxWx3 BGR 이미지.
        target_size: (width, height) 크기로 비율 유지하며 축소.

    Returns:
        QPixmap 인스턴스.
    """
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtCore import Qt

    if bgr_image is None or bgr_image.size == 0:
        return QPixmap()

    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    pixmap = QPixmap.fromImage(qimg)

    if target_size is not None:
        pixmap = pixmap.scaled(
            target_size[0],
            target_size[1],
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return pixmap


def setup_logging(level: int = logging.INFO) -> None:
    """프로젝트 공용 로깅 설정."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
