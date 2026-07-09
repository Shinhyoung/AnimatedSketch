"""다인 OSC UDP 수신기.

sender(multi_pose_sender.py)로부터 오는 다인 pose + face 브로드캐스트를 track_id
단위로 스레드-안전 스냅샷 dict에 저장한다.

OSC 주소 매핑:
    /pose/{tid}/frame  → PoseSnapshot(tid=tid, keypoints, bbox, ts)
    /face/{tid}/name   → self._name_by_tid[tid] = name
    /session/roster    → self._roster
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersonPose:
    track_id: int
    person_conf: float
    bbox: Tuple[float, float, float, float]
    keypoints_xy: np.ndarray  # (17, 2)
    keypoints_conf: np.ndarray  # (17,)
    keypoints_z: np.ndarray  # (17,) meters. 0.0 은 depth 없음(fallback).
    sender_ts: float
    received_at: float
    sequence: int


class MultiPoseReceiver:
    """OSC UDP 서버 (daemon 스레드). track_id 단위로 최신 스냅샷을 latest-wins.

    read APIs are thread-safe. Consumers pull latest per-tid or full snapshot dict.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._latest_by_tid: Dict[int, PersonPose] = {}
        self._name_by_tid: Dict[int, str] = {}
        self._name_conf_by_tid: Dict[int, float] = {}
        self._roster: List[str] = []
        self._frame_size: Tuple[int, int] = (640, 480)  # 기본값, /session/frame_size로 갱신
        self._seq_counter = 0
        self._server = None
        self._thread: Optional[threading.Thread] = None
        self._started = False

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        from pythonosc import dispatcher as osc_dispatcher
        from pythonosc import osc_server

        disp = osc_dispatcher.Dispatcher()
        # 정규식으로 track_id를 뽑아내기 위한 wildcard
        disp.map("/pose/*/frame", self._on_pose_wild, needs_reply_address=False)
        disp.map("/face/*/name", self._on_face_wild, needs_reply_address=False)
        disp.map("/session/roster", self._on_roster, needs_reply_address=False)
        disp.map("/session/frame_size", self._on_frame_size, needs_reply_address=False)

        self._server = osc_server.ThreadingOSCUDPServer((self.host, self.port), disp)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="MultiPoseReceiver",
            daemon=True,
        )
        self._thread.start()
        self._started = True
        logger.info(f"MultiPoseReceiver listening on {self.host}:{self.port}")

    def stop(self) -> None:
        if not self._started:
            return
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        self._server = None
        self._thread = None
        self._started = False
        logger.info("MultiPoseReceiver stopped")

    # ---- OSC handlers ----------------------------------------------------
    def _extract_tid(self, address: str, prefix: str, suffix: str) -> Optional[int]:
        # address 예: "/pose/3/frame". prefix="/pose/", suffix="/frame"
        if not (address.startswith(prefix) and address.endswith(suffix)):
            return None
        middle = address[len(prefix): -len(suffix)] if suffix else address[len(prefix):]
        try:
            return int(middle)
        except ValueError:
            return None

    def _on_pose_wild(self, address: str, *args) -> None:
        tid = self._extract_tid(address, "/pose/", "/frame")
        if tid is None:
            logger.warning(f"pose 주소 파싱 실패: {address}")
            return
        # 지원 페이로드 스키마:
        #   OLD: [ts, conf, x1, y1, x2, y2, kp0.x, kp0.y, kp0.c, ...]           = 1+1+4+17*3 = 57
        #   NEW: [ts, conf, x1, y1, x2, y2, kp0.x, kp0.y, kp0.c, kp0.z, ...]    = 1+1+4+17*4 = 74
        expected_new = 1 + 1 + 4 + 17 * 4
        expected_old = 1 + 1 + 4 + 17 * 3
        has_z = len(args) == expected_new
        if not has_z and len(args) != expected_old:
            logger.warning(f"pose 페이로드 크기 불일치 tid={tid} args={len(args)}")
            return
        ts = float(args[0])
        conf = float(args[1])
        bbox = (float(args[2]), float(args[3]), float(args[4]), float(args[5]))
        if has_z:
            flat = np.asarray(args[6:], dtype=np.float32).reshape(17, 4)
            kp_xy = flat[:, :2].copy()
            kp_conf = flat[:, 2].copy()
            kp_z = flat[:, 3].copy()
        else:
            flat = np.asarray(args[6:], dtype=np.float32).reshape(17, 3)
            kp_xy = flat[:, :2].copy()
            kp_conf = flat[:, 2].copy()
            kp_z = np.zeros(17, dtype=np.float32)
        with self._lock:
            self._seq_counter += 1
            snap = PersonPose(
                track_id=tid, person_conf=conf, bbox=bbox,
                keypoints_xy=kp_xy, keypoints_conf=kp_conf,
                keypoints_z=kp_z,
                sender_ts=ts, received_at=time.monotonic(),
                sequence=self._seq_counter,
            )
            self._latest_by_tid[tid] = snap

    def _on_face_wild(self, address: str, *args) -> None:
        tid = self._extract_tid(address, "/face/", "/name")
        if tid is None or len(args) < 1:
            return
        name = str(args[0])
        score = float(args[1]) if len(args) > 1 else 0.0
        with self._lock:
            self._name_by_tid[tid] = name
            self._name_conf_by_tid[tid] = score

    def _on_roster(self, address: str, *args) -> None:
        with self._lock:
            self._roster = [str(a) for a in args]

    def _on_frame_size(self, address: str, *args) -> None:
        if len(args) >= 2:
            try:
                with self._lock:
                    self._frame_size = (int(args[0]), int(args[1]))
            except (TypeError, ValueError):
                pass

    def frame_size(self) -> Tuple[int, int]:
        with self._lock:
            return self._frame_size

    # ---- read APIs -------------------------------------------------------
    # 기본 stale 컷오프: 1초. 카메라가 30fps 이므로 33ms 이상 소식이 없으면 sender 가
    # 그 tid 를 놓친 상황. 1초 여유로 튐 방지.
    STALE_MAX_AGE = 1.0

    def snapshot(self, prune_max_age: Optional[float] = None) -> Dict[int, PersonPose]:
        with self._lock:
            self._prune_locked(
                prune_max_age if prune_max_age is not None else self.STALE_MAX_AGE
            )
            return dict(self._latest_by_tid)

    def name_for(self, track_id: int) -> Optional[str]:
        with self._lock:
            return self._name_by_tid.get(track_id)

    def track_id_for(self, name: str) -> Optional[int]:
        with self._lock:
            for tid, n in self._name_by_tid.items():
                if n == name:
                    return tid
        return None

    def all_name_mappings(self, prune_max_age: Optional[float] = None) -> Dict[int, str]:
        with self._lock:
            self._prune_locked(
                prune_max_age if prune_max_age is not None else self.STALE_MAX_AGE
            )
            return dict(self._name_by_tid)

    def roster(self) -> List[str]:
        with self._lock:
            return list(self._roster)

    def _prune_locked(self, max_age: float) -> None:
        """락 안에서 호출되는 auto-prune. snapshot/name_mappings 조회마다 실행."""
        now = time.monotonic()
        drop = [t for t, s in self._latest_by_tid.items()
                if (now - s.received_at) > max_age]
        for t in drop:
            del self._latest_by_tid[t]
            self._name_by_tid.pop(t, None)
            self._name_conf_by_tid.pop(t, None)

    def prune_stale(self, max_age: float = 1.0) -> None:
        """수동 호출용 (하위 호환). auto-prune 이 켜져 있어도 그대로 동작."""
        with self._lock:
            self._prune_locked(max_age)

    def __enter__(self) -> "MultiPoseReceiver":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


# ---- 자체 테스트 (fake sender) --------------------------------------
def _self_test() -> int:
    from pythonosc.udp_client import SimpleUDPClient
    port = 9877
    with MultiPoseReceiver(port=port) as rx:
        client = SimpleUDPClient("127.0.0.1", port)
        for tid in (1, 2, 3):
            for f in range(10):
                # NEW payload: kp0.x, kp0.y, kp0.c, kp0.z
                payload: List[float] = [time.time(), 0.9, 100.0, 200.0, 200.0, 400.0]
                for j in range(17):
                    payload.extend([100.0 + j + f, 200.0 + j, 0.85, 2.0 + j * 0.01])
                client.send_message(f"/pose/{tid}/frame", payload)
                time.sleep(0.005)
        client.send_message("/face/1/name", ["Alice", 0.87])
        client.send_message("/face/2/name", ["Bob", 0.72])
        client.send_message("/session/roster", ["Alice", "Bob", "Charlie"])
        time.sleep(0.2)

        snap = rx.snapshot()
        names = rx.all_name_mappings()
        roster = rx.roster()
        assert set(snap.keys()) == {1, 2, 3}, f"tid 집합 불일치: {set(snap.keys())}"
        assert names.get(1) == "Alice" and names.get(2) == "Bob", names
        assert roster == ["Alice", "Bob", "Charlie"], roster
        print(f"OK: 3 tids, names={names}, roster={roster}")
        for tid, s in snap.items():
            print(f"  tid={tid} kp[0]={s.keypoints_xy[0]} seq={s.sequence}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import sys
    sys.exit(_self_test())
