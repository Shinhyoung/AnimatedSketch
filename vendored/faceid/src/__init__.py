"""Vendored FaceID core modules.

Copied from https://github.com/(same author)/faceid_single with light adaptation
for the AnimagedDrawing_CM multi-person live mirror. See ../ATTRIBUTION.md
for the exact source commit.

Exposed API:
    FaceDetector, DetectedFace  — SCRFD-based detection
    FaceRecognizer              — AdaFace embedding
    FaceDatabase                — pickle-backed enrollment DB
    align_face                  — 5-pt ArcFace warp
    FaceAugmentor, AugmentConfig — optional multi-view + traditional aug
    Landmark68Detector          — optional FAN 68-pt landmarks
"""

from .detector import FaceDetector, DetectedFace  # noqa: F401
from .recognizer import FaceRecognizer  # noqa: F401
from .face_db import FaceDatabase, PersonEntry, UNKNOWN_LABEL  # noqa: F401
from .align import align_face  # noqa: F401
from .augmentor import FaceAugmentor, AugmentConfig  # noqa: F401
from .landmark68 import Landmark68Detector  # noqa: F401
from .utils import (  # noqa: F401
    cosine_similarity,
    l2_normalize,
    preprocess_for_adaface,
    load_config,
)
