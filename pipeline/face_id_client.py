"""vendored/faceid 를 얇게 감싸는 클라이언트.

M1 검증용 최소 API:
    FaceIdClient(models_dir).register(name, image_bgr)  -> embeddings 개수
    FaceIdClient(...).identify(image_bgr) -> (name, score) or ("Unknown", score)

다인 미러링 vision 서비스에서는 프레임 배치에 대해 여러 얼굴을 동시에 처리해야 하므로
후속 마일스톤에서 `identify_batch(faces: List[DetectedFace])` 같은 API도 추가한다.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _ensure_vendored_on_path() -> Path:
    """vendored/faceid 를 sys.path 앞쪽에 추가.

    vendored/faceid/src/ 안의 모듈들이 `from .utils import ...` 처럼 상대 import 를
    사용하므로 `src` 를 패키지로 인식시켜야 한다. 그래서 sys.path 에 그 부모(vendored/faceid)를
    올리고 `from src.xxx import ...` 형태로 로드한다.
    """
    here = Path(__file__).resolve().parent.parent
    vendored = here / "vendored" / "faceid"
    src = vendored / "src"
    if not src.exists():
        raise FileNotFoundError(
            f"vendored/faceid/src 미발견: {src}. setup_env.{{sh,bat}} 을 다시 실행하거나 "
            "저장소 상태를 확인하세요."
        )
    if str(vendored) not in sys.path:
        sys.path.insert(0, str(vendored))
    return vendored


class FaceIdClient:
    """벤더링된 SCRFD + AdaFace + FaceDatabase 를 하나로 묶은 클라이언트."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        scrfd_model: Optional[str | Path] = None,
        adaface_model: Optional[str | Path] = None,
        det_thresh: float = 0.5,
        det_size: Tuple[int, int] = (640, 640),
        ctx_id: int = 0,
        similarity_threshold: float = 0.45,
        use_gpu: bool = True,
        traditional_aug_only: bool = True,
    ) -> None:
        vendored = _ensure_vendored_on_path()
        default_models = vendored / "models"
        self.scrfd_path = Path(scrfd_model or default_models / "scrfd_10g_bnkps.onnx")
        self.adaface_path = Path(adaface_model or default_models / "adaface_ir101.onnx")

        # 지연 import — sys.path 조정 뒤여야 함
        from src.detector import FaceDetector  # type: ignore
        from src.recognizer import FaceRecognizer  # type: ignore
        from src.face_db import FaceDatabase  # type: ignore
        from src.align import align_face  # type: ignore

        self._align_face = align_face
        self.detector = FaceDetector(
            model_path=self.scrfd_path,
            ctx_id=ctx_id,
            det_thresh=det_thresh,
            det_size=det_size,
        )
        self.recognizer = FaceRecognizer(
            model_path=self.adaface_path,
            color_order="BGR",
            use_gpu=use_gpu,
        )
        self.db = FaceDatabase(db_path=db_path)
        self.similarity_threshold = float(similarity_threshold)

        # augmentor: 3DDFA/FAN 없이 전통 증강만 사용 (M1 목적)
        from src.augmentor import FaceAugmentor, AugmentConfig  # type: ignore
        self.augmentor: Optional[FaceAugmentor] = None
        if traditional_aug_only:
            self.augmentor = FaceAugmentor(
                config=AugmentConfig(),
                detector=self.detector,
                landmark68_detector=None,
                device="cuda:0" if use_gpu else "cpu",
            )
        logger.info(
            "FaceIdClient ready. scrfd=%s adaface=%s db=%d entries",
            self.scrfd_path.name,
            self.adaface_path.name,
            len(self.db),
        )

    # ------------------------------------------------------------------
    # 등록
    # ------------------------------------------------------------------
    def register(self, name: str, image_bgr: np.ndarray) -> int:
        """정면 1장을 받아 augmentation 후 임베딩 여러 개로 등록.

        Returns:
            등록된 임베딩 개수.
        """
        face = self.detector.detect_largest(image_bgr)
        if face is None:
            raise ValueError("얼굴을 검출하지 못했습니다.")

        aligned_original = self._align_face(image_bgr, face.landmarks, output_size=112)
        aligned_list: List[np.ndarray] = [aligned_original]

        if self.augmentor is not None:
            try:
                augmented = self.augmentor.apply_traditional_aug(aligned_original)
                aligned_list.extend(augmented)
            except Exception:
                logger.exception("전통 증강 실패 — 원본만 등록")

        embeddings = [self.recognizer.get_embedding(a) for a in aligned_list]
        self.db.register(name=name, embeddings=embeddings, mode="single_photo_augmented")
        return len(embeddings)

    def register_multi(self, name: str, images_bgr: List[np.ndarray]) -> int:
        """여러 사진을 등록. 각 사진마다 검출·정렬·임베딩만 수행."""
        if not images_bgr:
            raise ValueError("images_bgr가 비어 있습니다.")
        embeddings: List[np.ndarray] = []
        for i, img in enumerate(images_bgr):
            face = self.detector.detect_largest(img)
            if face is None:
                logger.warning("[register_multi] 이미지 %d: 얼굴 미검출 — 스킵", i)
                continue
            aligned = self._align_face(img, face.landmarks, output_size=112)
            embeddings.append(self.recognizer.get_embedding(aligned))
        if not embeddings:
            raise ValueError("등록 가능한 얼굴이 없습니다.")
        self.db.register(name=name, embeddings=embeddings, mode="multi_photo")
        return len(embeddings)

    # ------------------------------------------------------------------
    # 식별
    # ------------------------------------------------------------------
    def identify(self, image_bgr: np.ndarray) -> Tuple[str, float]:
        """이미지에서 가장 큰 얼굴을 검출해 식별."""
        face = self.detector.detect_largest(image_bgr)
        if face is None:
            return ("Unknown", 0.0)
        aligned = self._align_face(image_bgr, face.landmarks, output_size=112)
        emb = self.recognizer.get_embedding(aligned)
        return self.db.identify(emb, threshold=self.similarity_threshold)

    def identify_from_aligned(self, aligned_bgr_112: np.ndarray) -> Tuple[str, float]:
        """이미 112x112로 정렬된 얼굴 crop에서 임베딩·식별."""
        emb = self.recognizer.get_embedding(aligned_bgr_112)
        return self.db.identify(emb, threshold=self.similarity_threshold)

    def identify_face_crop(
        self, image_bgr: np.ndarray, landmarks_5pt: np.ndarray
    ) -> Tuple[str, float]:
        """이미 검출된 얼굴의 landmark로 정렬 → 임베딩 → 식별."""
        aligned = self._align_face(image_bgr, landmarks_5pt, output_size=112)
        emb = self.recognizer.get_embedding(aligned)
        return self.db.identify(emb, threshold=self.similarity_threshold)

    def list_registered(self) -> List[str]:
        return self.db.list_registered()

    def remove(self, name: str) -> bool:
        return self.db.remove(name)
