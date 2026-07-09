"""One Euro Filter 기반 다인 pose 스무더.

One Euro Filter (Casiez, Roussel, Vogel 2012):
    - low-latency + noise-reduction 을 동시에 얻는 low-pass 계열 필터
    - 두 파라미터로 조정 가능:
        min_cutoff : 정지 상태의 잘라내기 주파수 (작을수록 더 강한 스무딩)
        beta       : 속도-기반 적응 계수 (클수록 빠른 움직임에 민감)
    - 상태: 이전 값 + 이전 미분값만 필요 (Kalman 대비 훨씬 단순)

다인 미러링 sender 에서 (track_id, joint_idx) 조합마다 X·Y·conf 각각을 별도 필터로 통과.
bbox 4개 값 (x1,y1,x2,y2) 도 각각 별도 필터.

track_id 가 소멸하면 해당 상태를 제거.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


def _smoothing_factor(t_e: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


def _exp_smoothing(a: float, x: float, x_prev: float) -> float:
    return a * x + (1.0 - a) * x_prev


@dataclass
class _OneEuroState:
    """단일 스칼라 채널의 One Euro 상태."""
    x_prev: float = 0.0
    dx_prev: float = 0.0
    t_prev: float = 0.0
    initialized: bool = False


class OneEuroFilter:
    """단일 스칼라 One Euro 필터."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007,
                 d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._state = _OneEuroState()

    def filter(self, x: float, t_now: float) -> float:
        s = self._state
        if not s.initialized:
            s.x_prev = float(x)
            s.dx_prev = 0.0
            s.t_prev = float(t_now)
            s.initialized = True
            return float(x)

        t_e = max(t_now - s.t_prev, 1e-6)
        # 미분값에 대한 low-pass
        a_d = _smoothing_factor(t_e, self.d_cutoff)
        dx = (float(x) - s.x_prev) / t_e
        dx_hat = _exp_smoothing(a_d, dx, s.dx_prev)

        # 값에 대한 low-pass (cutoff 는 |dx_hat| 에 따라 적응)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(t_e, cutoff)
        x_hat = _exp_smoothing(a, float(x), s.x_prev)

        s.x_prev = x_hat
        s.dx_prev = dx_hat
        s.t_prev = float(t_now)
        return x_hat


@dataclass
class _KeypointFilters:
    """단일 사람의 17 keypoint × (x, y, z) + 4 bbox 필터 상태."""
    kp: list = field(default_factory=list)  # [(fx, fy, fz)] × 17
    bbox: list = field(default_factory=list)  # 4 개

    @classmethod
    def create(cls, min_cutoff: float, beta: float) -> "_KeypointFilters":
        kp = [
            (
                OneEuroFilter(min_cutoff, beta),
                OneEuroFilter(min_cutoff, beta),
                OneEuroFilter(min_cutoff, beta * 0.5),  # z 는 더 스무드하게 (depth 잡음 큼)
            )
            for _ in range(17)
        ]
        bbox = [OneEuroFilter(min_cutoff, beta) for _ in range(4)]
        return cls(kp=kp, bbox=bbox)


class MultiPoseSmoother:
    """다인 sender 에서 사용하는 (track_id → filters) 매니저.

    사용:
        smoother = MultiPoseSmoother(min_cutoff=1.0, beta=0.007)
        for person in people:
            kp_xy, bbox = smoother.smooth(
                tid=person.track_id,
                kp_xy=person.keypoints_xy, bbox=person.bbox,
                t_now=time.monotonic(),
            )
        smoother.prune_stale(active_tids)  # 사라진 tid 제거
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self._per_tid: Dict[int, _KeypointFilters] = {}

    def _ensure(self, tid: int) -> _KeypointFilters:
        st = self._per_tid.get(tid)
        if st is None:
            st = _KeypointFilters.create(self.min_cutoff, self.beta)
            self._per_tid[tid] = st
        return st

    def smooth(
        self,
        tid: int,
        kp_xy: np.ndarray,      # (17, 2)
        bbox: Tuple[float, float, float, float],
        t_now: float,
        kp_z: Optional[np.ndarray] = None,   # (17,) 미터. NaN 이 있으면 해당 조인트는 z 필터 스킵
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float], Optional[np.ndarray]]:
        import math
        st = self._ensure(tid)
        # keypoints xy
        out_kp = np.empty_like(kp_xy, dtype=np.float32)
        for j in range(17):
            fx, fy, _fz = st.kp[j]
            out_kp[j, 0] = fx.filter(float(kp_xy[j, 0]), t_now)
            out_kp[j, 1] = fy.filter(float(kp_xy[j, 1]), t_now)
        # keypoints z
        out_z: Optional[np.ndarray] = None
        if kp_z is not None:
            out_z = np.empty_like(kp_z, dtype=np.float32)
            for j in range(17):
                _fx, _fy, fz = st.kp[j]
                z_in = float(kp_z[j])
                if math.isnan(z_in):
                    out_z[j] = math.nan
                else:
                    out_z[j] = fz.filter(z_in, t_now)
        # bbox
        b = [st.bbox[i].filter(float(bbox[i]), t_now) for i in range(4)]
        return out_kp, (b[0], b[1], b[2], b[3]), out_z

    def prune(self, active_tids) -> None:
        """활성 tid 집합에 없는 상태 제거."""
        drop = [t for t in self._per_tid.keys() if t not in active_tids]
        for t in drop:
            del self._per_tid[t]

    def reset(self) -> None:
        self._per_tid.clear()
