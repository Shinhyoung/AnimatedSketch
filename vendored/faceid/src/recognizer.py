"""AdaFace 임베딩 추출 모듈."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np

from .utils import l2_normalize, preprocess_for_adaface

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """AdaFace ONNX 기반 얼굴 임베딩 추출기."""

    def __init__(
        self,
        model_path: str | Path,
        color_order: str = "BGR",
        use_gpu: bool = True,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"AdaFace 모델 파일을 찾을 수 없습니다: {model_path}\n"
                "scripts/convert_adaface_to_onnx.py 로 모델을 변환하세요."
            )

        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as e:
            raise ImportError(
                "onnxruntime-gpu 패키지가 필요합니다. "
                "'pip install onnxruntime-gpu' 후 다시 시도하세요."
            ) from e

        self._color_order = color_order.upper()
        if self._color_order not in {"BGR", "RGB"}:
            raise ValueError("color_order는 'BGR' 또는 'RGB'여야 합니다.")

        providers: List[str] = []
        if use_gpu:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )
        active_providers = self._session.get_providers()
        self._on_gpu = "CUDAExecutionProvider" in active_providers
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        logger.info(
            "AdaFace 로드 완료: %s (providers=%s, color=%s)",
            model_path.name,
            active_providers,
            self._color_order,
        )

    @property
    def is_on_gpu(self) -> bool:
        return self._on_gpu

    def get_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """단일 정렬 얼굴(112x112 BGR)에서 512차원 임베딩 추출."""
        blob = preprocess_for_adaface(aligned_face, self._color_order)
        outputs = self._session.run([self._output_name], {self._input_name: blob})
        emb = np.asarray(outputs[0])
        emb = emb.reshape(-1)
        return l2_normalize(emb)

    def get_embeddings_batch(self, faces: List[np.ndarray]) -> np.ndarray:
        """여러 정렬 얼굴에 대해 배치 임베딩 추출.

        Returns:
            (N, 512) L2 정규화 임베딩.
        """
        if not faces:
            return np.zeros((0, 512), dtype=np.float32)

        blobs = [preprocess_for_adaface(f, self._color_order) for f in faces]
        batch = np.concatenate(blobs, axis=0).astype(np.float32)

        outputs = self._session.run([self._output_name], {self._input_name: batch})
        embs = np.asarray(outputs[0])
        embs = embs.reshape(embs.shape[0], -1)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
        return (embs / norms).astype(np.float32)
