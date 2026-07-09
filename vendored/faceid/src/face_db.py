"""얼굴 임베딩 데이터베이스 관리 모듈."""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .utils import l2_normalize

logger = logging.getLogger(__name__)

RegistrationMode = str  # "single_photo_augmented" | "multi_photo"
UNKNOWN_LABEL = "Unknown"


@dataclass
class PersonEntry:
    """DB에 저장되는 1인 단위 엔트리."""

    embeddings: List[np.ndarray]
    mean_embedding: np.ndarray
    registration_mode: RegistrationMode
    num_images: int
    registered_at: str


class FaceDatabase:
    """얼굴 임베딩 DB. pickle 파일로 영속화."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._entries: Dict[str, PersonEntry] = {}
        # 식별 가속용 캐시 (등록/삭제/로드 시 무효화)
        self._stack_cache: Dict[str, np.ndarray] = {}
        if self._db_path.exists():
            self.load()
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("새 얼굴 DB를 생성합니다: %s", self._db_path)

    def _stacked(self, name: str) -> np.ndarray:
        """이름별 임베딩 행렬 (N, 512)를 캐시해서 반환."""
        cached = self._stack_cache.get(name)
        if cached is not None:
            return cached
        entry = self._entries[name]
        stacked = np.stack(entry.embeddings, axis=0).astype(np.float32)
        self._stack_cache[name] = stacked
        return stacked

    def register(
        self,
        name: str,
        embeddings: List[np.ndarray],
        mode: RegistrationMode = "multi_photo",
    ) -> None:
        """이름 + 임베딩 리스트를 등록한다."""
        name = name.strip()
        if not name:
            raise ValueError("이름이 비어 있습니다.")
        if name == UNKNOWN_LABEL:
            raise ValueError(f"'{UNKNOWN_LABEL}'은 예약된 이름입니다.")
        if not embeddings:
            raise ValueError("등록할 임베딩이 없습니다.")

        normalized = [l2_normalize(e) for e in embeddings]
        mean = np.mean(np.stack(normalized, axis=0), axis=0)
        mean = l2_normalize(mean)

        self._entries[name] = PersonEntry(
            embeddings=normalized,
            mean_embedding=mean,
            registration_mode=mode,
            num_images=len(normalized),
            registered_at=datetime.now().isoformat(timespec="seconds"),
        )
        self._stack_cache.pop(name, None)
        self.save()
        logger.info("등록 완료: %s (%d장, %s)", name, len(normalized), mode)

    def identify(
        self,
        embedding: np.ndarray,
        threshold: float = 0.45,
    ) -> Tuple[str, float]:
        """쿼리 임베딩으로 가장 가까운 인물을 찾는다.

        Args:
            embedding: 쿼리 임베딩 (L2 정규화 권장).
            threshold: 유사도 임계값.

        Returns:
            (이름 또는 "Unknown", 최대 유사도)
        """
        if not self._entries:
            return UNKNOWN_LABEL, 0.0

        query = l2_normalize(embedding).astype(np.float32)

        best_name = UNKNOWN_LABEL
        best_score = -1.0
        for name, entry in self._entries.items():
            mean_score = float(np.dot(query, entry.mean_embedding))
            stacked = self._stacked(name)
            max_indiv = float(np.max(stacked @ query))
            score = max(mean_score, max_indiv)
            if score > best_score:
                best_score = score
                best_name = name

        if best_score < threshold:
            return UNKNOWN_LABEL, max(best_score, 0.0)
        return best_name, best_score

    def remove(self, name: str) -> bool:
        """이름으로 등록 삭제."""
        if name in self._entries:
            del self._entries[name]
            self._stack_cache.pop(name, None)
            self.save()
            logger.info("삭제 완료: %s", name)
            return True
        return False

    def list_registered(self) -> List[str]:
        return sorted(self._entries.keys())

    def get_info(self, name: str) -> dict:
        if name not in self._entries:
            return {}
        e = self._entries[name]
        return {
            "name": name,
            "num_images": e.num_images,
            "registration_mode": e.registration_mode,
            "registered_at": e.registered_at,
        }

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def save(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db_path.open("wb") as f:
            pickle.dump(self._entries, f)

    def load(self) -> None:
        try:
            with self._db_path.open("rb") as f:
                self._entries = pickle.load(f)
            self._stack_cache.clear()
            logger.info("얼굴 DB 로드: %s (%d명)", self._db_path, len(self._entries))
        except Exception:
            logger.exception("DB 로드 실패 — 빈 DB로 초기화")
            self._entries = {}
            self._stack_cache.clear()
