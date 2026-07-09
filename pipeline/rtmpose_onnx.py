"""RTMPose ONNX 얼굴 pose 어댑터.

rtmlib.RTMPose를 얇게 감싸 우리 sender에서 부르기 쉬운 형태로 노출.

특징:
    - ONNX Runtime 위에서 실행 (base env의 CUDA/CPU EP 재사용)
    - Top-down 방식: YOLO detect+track이 준 person bbox마다 crop → RTMPose → 17 COCO keypoints
    - 결과: (N, 17, 2) xy + (N, 17) confidence

캐시 모델 우선순위:
    1. `vendored/rtmpose/models/` (사용자가 배치한 것)
    2. `~/.cache/rtmlib/hub/checkpoints/rtmpose*.onnx` (rtmlib이 자동 다운로드한 것)
    3. rtmlib이 요청 시 다운로드 (첫 실행 시 인터넷 필요)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _resolve_model_path(explicit: Optional[str] = None) -> Optional[Path]:
    """RTMPose ONNX 경로 탐색.

    1) explicit 인자
    2) 프로젝트 vendored 디렉터리
    3) rtmlib 캐시 (기본 ~/.cache/rtmlib/hub/checkpoints/)
    """
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p

    project_root = Path(__file__).resolve().parent.parent
    vendored = project_root / "vendored" / "rtmpose" / "models"
    for cand in ("rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx",
                 "rtmpose-m_simcc-body7_pt-body7_420e-256x192.onnx",
                 "rtmpose-s_simcc-body7_pt-body7_420e-256x192.onnx"):
        if (vendored / cand).exists():
            return vendored / cand

    cache = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
    if cache.exists():
        found = sorted(cache.glob("rtmpose-*.onnx"), reverse=True)
        if found:
            return found[0]
    return None


def _input_size_from_filename(model_path: Path) -> Tuple[int, int]:
    """파일명에 담긴 크기(예: '384x288') → (w, h) 튜플. 기본 (192, 256)."""
    name = model_path.name
    # 예: rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx
    import re
    m = re.search(r"(\d+)x(\d+)", name)
    if m:
        h = int(m.group(1))
        w = int(m.group(2))
        return (w, h)
    return (192, 256)


class RTMPoseEstimator:
    """다인 pose 추론 (YOLO detect + RTMPose ONNX)."""

    def __init__(
        self,
        onnx_model: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        model_path = _resolve_model_path(onnx_model)
        if model_path is None:
            raise FileNotFoundError(
                "RTMPose ONNX 모델을 찾을 수 없음. "
                "vendored/rtmpose/models/ 또는 rtmlib 캐시에 배치하거나 "
                "인터넷에 연결해 rtmlib이 자동 다운로드하도록 하세요."
            )
        input_size = _input_size_from_filename(model_path)
        logger.info(f"RTMPose 로드: {model_path.name} input_size={input_size}")

        try:
            from rtmlib import RTMPose  # type: ignore
        except ImportError as e:
            raise ImportError(
                "rtmlib 패키지가 필요합니다. "
                "'pip install rtmlib' 후 재실행하세요."
            ) from e

        self._impl = RTMPose(
            onnx_model=str(model_path),
            model_input_size=input_size,
            backend="onnxruntime",
            device=device,
            to_openpose=False,  # COCO 17 순서 유지
        )
        self.model_path = model_path
        self.input_size = input_size

    def infer(
        self,
        image_bgr: np.ndarray,
        bboxes: Sequence[Sequence[float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """N인 pose 추론.

        Args:
            image_bgr: HxWx3 프레임.
            bboxes: N개의 (x1, y1, x2, y2). YOLO 순서 그대로 유지 가능.

        Returns:
            keypoints_xy: (N, 17, 2) float32
            keypoints_conf: (N, 17) float32
        """
        if not bboxes:
            return (
                np.zeros((0, 17, 2), dtype=np.float32),
                np.zeros((0, 17), dtype=np.float32),
            )
        # rtmlib 은 [[x1,y1,x2,y2], ...] 형식 list 를 기대
        bbox_list = [list(map(float, b)) for b in bboxes]
        kp, sc = self._impl(image_bgr, bboxes=bbox_list)
        kp = np.asarray(kp, dtype=np.float32)
        sc = np.asarray(sc, dtype=np.float32)
        # rtmlib 은 keypoint 개수를 모델에 따라 다르게 낼 수 있음.
        # COCO-body 17 을 가정.
        if kp.ndim == 3 and kp.shape[1] > 17:
            kp = kp[:, :17, :]
            sc = sc[:, :17] if sc.ndim == 2 else sc
        return kp, sc
