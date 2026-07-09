"""SCRFD 기반 얼굴 검출 모듈."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """검출된 얼굴 한 건."""

    bbox: np.ndarray          # [x1, y1, x2, y2] float32
    score: float              # 검출 신뢰도 (0~1)
    landmarks: np.ndarray     # (5, 2) 5-포인트 랜드마크

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


class FaceDetector:
    """SCRFD ONNX 모델을 이용한 얼굴 검출기."""

    def __init__(
        self,
        model_path: str | Path,
        ctx_id: int = 0,
        det_thresh: float = 0.5,
        det_size: Tuple[int, int] = (640, 640),
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"SCRFD 모델 파일을 찾을 수 없습니다: {model_path}\n"
                "InsightFace 모델 zoo에서 scrfd_10g_bnkps.onnx 를 다운로드해 "
                "models/ 디렉토리에 배치하세요."
            )

        try:
            from insightface.model_zoo import get_model  # type: ignore
        except ImportError as e:
            raise ImportError(
                "insightface 패키지가 필요합니다. 'pip install insightface' 후 다시 시도하세요."
            ) from e

        self._model = get_model(str(model_path))
        self._model.prepare(
            ctx_id=ctx_id,
            det_thresh=det_thresh,
            input_size=tuple(det_size),
        )
        self._det_thresh = det_thresh
        logger.info(
            "SCRFD 로드 완료: %s (ctx=%d, thresh=%.2f, size=%s)",
            model_path.name,
            ctx_id,
            det_thresh,
            det_size,
        )

    def detect(self, image: np.ndarray) -> List[DetectedFace]:
        """BGR 이미지에서 얼굴을 검출한다."""
        if image is None or image.size == 0:
            return []

        try:
            bboxes, kpss = self._model.detect(image, max_num=0, metric="default")
        except Exception:
            logger.exception("SCRFD 검출 실패")
            return []

        results: List[DetectedFace] = []
        if bboxes is None or len(bboxes) == 0:
            return results

        for i, bbox in enumerate(bboxes):
            score = float(bbox[4])
            if score < self._det_thresh:
                continue
            kps = kpss[i] if kpss is not None else None
            if kps is None or kps.shape != (5, 2):
                continue
            results.append(
                DetectedFace(
                    bbox=bbox[:4].astype(np.float32),
                    score=score,
                    landmarks=kps.astype(np.float32),
                )
            )
        return results

    def detect_largest(self, image: np.ndarray) -> DetectedFace | None:
        """가장 큰 얼굴 한 개만 반환. 없으면 None."""
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: f.area)
