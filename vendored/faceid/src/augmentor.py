"""정면 1장 → 3D 기반 멀티뷰 + 전통 증강 모듈.

3DDFA_V2 / face_pose_augmentation 패키지가 설치되어 있지 않거나 빌드에 실패한
환경에서도 전통 증강만으로 동작하도록 폴백 처리되어 있다.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .align import align_face
from .detector import DetectedFace, FaceDetector
from .landmark68 import Landmark68Detector

logger = logging.getLogger(__name__)


@dataclass
class AugmentConfig:
    yaw_angles: List[float] = field(
        default_factory=lambda: [-30.0, -15.0, 0.0, 15.0, 30.0]
    )
    pitch_angles: List[float] = field(default_factory=lambda: [-10.0, 0.0, 10.0])
    max_views: int = 7
    brightness_range: Tuple[float, float] = (0.85, 1.15)
    noise_sigma: float = 0.01
    rotation_range: Tuple[float, float] = (-5.0, 5.0)
    enable_flip: bool = True
    enable_color_shift: bool = True


def _select_view_combinations(
    yaws: List[float], pitches: List[float], max_views: int
) -> List[Tuple[float, float]]:
    """원본(0,0)을 반드시 포함하고 나머지는 균등하게 분포되도록 (pitch, yaw) 조합 선택."""
    combos: List[Tuple[float, float]] = []
    if 0.0 in yaws and 0.0 in pitches:
        combos.append((0.0, 0.0))

    candidates: List[Tuple[float, float]] = []
    for p in pitches:
        for y in yaws:
            if (p, y) == (0.0, 0.0):
                continue
            candidates.append((p, y))

    if not candidates:
        return combos

    n_more = max(0, max_views - len(combos))
    if n_more >= len(candidates):
        combos.extend(candidates)
    else:
        idxs = np.linspace(0, len(candidates) - 1, num=n_more, dtype=int)
        for i in idxs:
            combos.append(candidates[int(i)])

    return combos[:max_views]


class FaceAugmentor:
    """3DDFA 기반 멀티뷰 + 전통 증강 파이프라인."""

    def __init__(
        self,
        config: AugmentConfig,
        detector: Optional[FaceDetector] = None,
        landmark68_detector: Optional[Landmark68Detector] = None,
        device: str = "cuda:0",
    ) -> None:
        self._config = config
        self._detector = detector
        self._landmark68 = landmark68_detector
        self._device = device
        self._tddfa = None
        self._pose_aug = None
        self._tddfa_decode = None
        self._three_d_available = False
        self._tried_init = False

    # ------------------------------------------------------------------ #
    # 3DDFA 지연 초기화
    # ------------------------------------------------------------------ #
    def _ensure_3d_engines(self) -> bool:
        """3DDFA + FacePoseAugmentor를 한 번만 로드한다."""
        if self._tried_init:
            return self._three_d_available
        self._tried_init = True
        try:
            from ibug.face_pose_augmentation import (  # type: ignore
                TDDFAPredictor,
                FacePoseAugmentor,
            )

            self._tddfa = TDDFAPredictor(device=self._device)
            self._pose_aug = FacePoseAugmentor()
            self._tddfa_decode = TDDFAPredictor.decode
            self._three_d_available = True
            logger.info("3DDFA + FacePoseAugmentor 초기화 완료 (device=%s)", self._device)
        except Exception as e:
            logger.warning(
                "3DDFA/face_pose_augmentation 로드 실패 — 전통 증강만 사용합니다: %s", e
            )
            self._three_d_available = False
        return self._three_d_available

    @property
    def three_d_available(self) -> bool:
        return self._three_d_available if self._tried_init else False

    # ------------------------------------------------------------------ #
    # 3D 멀티뷰 생성
    # ------------------------------------------------------------------ #
    def generate_multiview(
        self,
        image: np.ndarray,
        landmarks_68: np.ndarray,
    ) -> List[np.ndarray]:
        """3D 복원 → 지정된 (yaw, pitch) 조합으로 멀티뷰 렌더링."""
        if not self._ensure_3d_engines():
            return [image.copy()]

        combos = _select_view_combinations(
            self._config.yaw_angles,
            self._config.pitch_angles,
            self._config.max_views,
        )
        if not combos:
            return [image.copy()]

        try:
            tddfa_raw = self._tddfa(image, landmarks_68, rgb=False)  # type: ignore[misc]
            tddfa_result = self._tddfa_decode(tddfa_raw)[0]  # type: ignore[misc]
        except Exception:
            logger.exception("3DDFA 추정 실패 — 원본만 반환")
            return [image.copy()]

        # face_pose_augmentation은 (pitch, yaw, roll) 라디안 입력.
        delta_poses = np.deg2rad(
            np.array(
                [[p, y, 0.0] for (p, y) in combos],
                dtype=np.float32,
            )
        )

        try:
            results = self._pose_aug(image, tddfa_result, delta_poses, landmarks_68)  # type: ignore[misc]
        except Exception:
            logger.exception("FacePoseAugmentor 호출 실패 — 원본만 반환")
            return [image.copy()]

        views: List[np.ndarray] = []
        for r in results:
            warped = r.get("warped_image") if isinstance(r, dict) else getattr(r, "warped_image", None)
            if warped is None:
                continue
            views.append(np.asarray(warped))

        if not views:
            views = [image.copy()]
        return views

    # ------------------------------------------------------------------ #
    # 전통 증강
    # ------------------------------------------------------------------ #
    def apply_traditional_aug(self, image: np.ndarray) -> List[np.ndarray]:
        """입력 1장에 대해 각각 독립적으로 변환을 적용한 결과 리스트를 반환."""
        out: List[np.ndarray] = []
        cfg = self._config

        if cfg.enable_flip:
            out.append(cv2.flip(image, 1))

        b_lo, b_hi = cfg.brightness_range
        if b_hi != 1.0:
            out.append(cv2.convertScaleAbs(image, alpha=b_hi, beta=0))
        if b_lo != 1.0:
            out.append(cv2.convertScaleAbs(image, alpha=b_lo, beta=0))

        if cfg.noise_sigma > 0.0:
            noise = np.random.normal(0.0, cfg.noise_sigma * 255.0, image.shape).astype(
                np.float32
            )
            noisy = np.clip(image.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            out.append(noisy)

        r_lo, r_hi = cfg.rotation_range
        if r_hi != 0.0 or r_lo != 0.0:
            angle = float(np.random.uniform(r_lo, r_hi))
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            rotated = cv2.warpAffine(
                image, M, (w, h), borderMode=cv2.BORDER_REFLECT_101
            )
            out.append(rotated)

        if cfg.enable_color_shift:
            warm = image.astype(np.float32)
            warm[..., 2] = np.clip(warm[..., 2] * 1.08, 0, 255)  # R 강화
            warm[..., 0] = np.clip(warm[..., 0] * 0.95, 0, 255)  # B 약화
            out.append(warm.astype(np.uint8))

            cool = image.astype(np.float32)
            cool[..., 0] = np.clip(cool[..., 0] * 1.08, 0, 255)  # B 강화
            cool[..., 2] = np.clip(cool[..., 2] * 0.95, 0, 255)  # R 약화
            out.append(cool.astype(np.uint8))

        return out

    # ------------------------------------------------------------------ #
    # 통합 파이프라인
    # ------------------------------------------------------------------ #
    def augment_single_photo(
        self,
        image: np.ndarray,
        detected_face: Optional[DetectedFace] = None,
        landmarks_68: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """정면 1장 → 정렬된 112x112 이미지 리스트 반환.

        Args:
            image: 원본 BGR 이미지.
            detected_face: 사전 검출 결과(없으면 self._detector로 검출).
            landmarks_68: 68-포인트 랜드마크. 없으면 3D 증강 스킵.

        Returns:
            정렬된 112x112 BGR 이미지 리스트 (원본 정렬 + 증강).
        """
        if detected_face is None:
            if self._detector is None:
                raise ValueError("얼굴이 사전 검출되지 않았고, 내부 검출기도 없습니다.")
            face = self._detector.detect_largest(image)
            if face is None:
                raise ValueError("얼굴을 찾을 수 없습니다.")
        else:
            face = detected_face

        aligned_original = align_face(image, face.landmarks, output_size=112)
        outputs: List[np.ndarray] = [aligned_original]

        # 3D 증강에 필요한 68-포인트 랜드마크가 없으면 FAN 검출기로 자동 추출.
        if landmarks_68 is None and self._landmark68 is not None:
            landmarks_68 = self._landmark68.detect_from_bbox(image, face.bbox)
            if landmarks_68 is None:
                logger.info("FAN 68-포인트 추출 실패 — 3D 증강 스킵")

        multi_views: List[np.ndarray] = []
        if landmarks_68 is not None and self._ensure_3d_engines():
            multi_views = self.generate_multiview(image, landmarks_68)
        elif landmarks_68 is None:
            logger.info("68-point landmarks 미제공 — 3D 증강 스킵")

        for view in multi_views:
            try:
                if self._detector is not None:
                    view_face = self._detector.detect_largest(view)
                else:
                    view_face = None

                if view_face is not None:
                    aligned_view = align_face(view, view_face.landmarks, output_size=112)
                else:
                    aligned_view = cv2.resize(view, (112, 112))
                outputs.append(aligned_view)
            except Exception:
                logger.exception("뷰 정렬 실패 — 해당 뷰 스킵")

        traditional_inputs = list(outputs)
        for base in traditional_inputs:
            try:
                aug_list = self.apply_traditional_aug(base)
                outputs.extend(aug_list)
            except Exception:
                logger.exception("전통 증강 실패 — 해당 베이스 스킵")

        deduped: List[np.ndarray] = []
        for img in outputs:
            if img.shape[:2] != (112, 112):
                img = cv2.resize(img, (112, 112))
            deduped.append(img)

        return deduped
