"""68-포인트 얼굴 랜드마크 검출 (FAN — Face Alignment Network).

3DDFA + face_pose_augmentation의 입력으로 쓰이는 68-포인트 랜드마크를
SCRFD 검출 결과(5-포인트)와 별도로 추출한다.

ibug.face_alignment.FANPredictor를 지연 초기화 방식으로 감싸며, 로드에
실패하면 None을 반환하여 호출자가 폴백 처리할 수 있게 한다.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class Landmark68Detector:
    """FAN 기반 68-포인트 랜드마크 검출기 (지연 로드)."""

    def __init__(self, device: str = "cuda:0", model_name: str = "2dfan2_alt") -> None:
        self._device = device
        self._model_name = model_name
        self._predictor = None
        self._tried_init = False
        self._available = False

    @property
    def available(self) -> bool:
        return self._available if self._tried_init else False

    def _ensure(self) -> bool:
        if self._tried_init:
            return self._available
        self._tried_init = True
        try:
            from ibug.face_alignment import FANPredictor  # type: ignore

            self._predictor = FANPredictor(
                device=self._device,
                model=FANPredictor.get_model(self._model_name),
            )
            self._available = True
            logger.info(
                "FANPredictor 초기화 완료 (model=%s, device=%s)",
                self._model_name,
                self._device,
            )
        except Exception as e:
            logger.warning("FANPredictor 로드 실패 — 68-포인트 검출 비활성: %s", e)
            self._available = False
        return self._available

    def detect_from_bbox(
        self,
        image: np.ndarray,
        bbox: np.ndarray,
    ) -> Optional[np.ndarray]:
        """단일 BBox에서 68-포인트 랜드마크를 추출."""
        if not self._ensure():
            return None
        face_boxes = np.asarray([bbox[:4]], dtype=np.float32)
        try:
            landmarks, _scores = self._predictor(image, face_boxes, rgb=False)  # type: ignore[misc]
        except Exception:
            logger.exception("FAN 추론 실패")
            return None
        if landmarks is None or len(landmarks) == 0:
            return None
        lms = np.asarray(landmarks[0])
        if lms.shape != (68, 2):
            logger.warning("FAN 결과 형태 비정상: %s", lms.shape)
            return None
        return lms.astype(np.float32)

    def detect_from_bboxes(
        self,
        image: np.ndarray,
        bboxes: List[np.ndarray],
    ) -> List[Optional[np.ndarray]]:
        """다수 BBox에 대해 68-포인트 랜드마크 일괄 추출."""
        if not self._ensure() or not bboxes:
            return [None] * len(bboxes)
        face_boxes = np.asarray([b[:4] for b in bboxes], dtype=np.float32)
        try:
            landmarks, _scores = self._predictor(image, face_boxes, rgb=False)  # type: ignore[misc]
        except Exception:
            logger.exception("FAN 배치 추론 실패")
            return [None] * len(bboxes)
        results: List[Optional[np.ndarray]] = []
        for lms in landmarks:
            arr = np.asarray(lms)
            if arr.shape == (68, 2):
                results.append(arr.astype(np.float32))
            else:
                results.append(None)
        return results
