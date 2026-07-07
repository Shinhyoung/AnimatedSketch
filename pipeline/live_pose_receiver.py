"""OSC UDP 서버: MediaPipe 33 landmarks 실시간 수신.

sender(별도 프로세스)가 매 프레임 아래 주소로 랜드마크를 보낸다.

    /pose/frame  args = [ts, lm0.x, lm0.y, lm0.z, lm1.x, ..., lm32.z]

수신 스레드는 백그라운드 daemon으로 돌고, `LivePoseReceiver.get_latest()`가
atomic 스냅샷 (ndarray shape (33,3), timestamp, sequence)을 반환한다.

1인 트래킹 전용. 다중 인원은 sender 쪽에서 track_id 기반 필터링 후 하나만
보내도록 한다.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


N_LANDMARKS = 33


@dataclass(frozen=True)
class PoseSnapshot:
    landmarks: np.ndarray  # (33, 3) float32, meters
    timestamp: float  # sender-side ts (seconds)
    received_at: float  # receiver-side monotonic clock
    sequence: int  # increments per received frame


class LivePoseReceiver:
    """OSC UDP 서버. sender→receiver 사이 지연을 최소화하기 위해 최신
    프레임만 보관 (queue 없이 latest-wins).
    """

    OSC_ADDRESS = "/pose/frame"
    EXPECTED_ARG_COUNT = 1 + N_LANDMARKS * 3  # ts + 33*(x,y,z)

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._latest: Optional[PoseSnapshot] = None
        self._sequence = 0
        self._server = None
        self._thread: Optional[threading.Thread] = None
        self._started = False

    def start(self) -> None:
        if self._started:
            return

        from pythonosc import dispatcher as osc_dispatcher
        from pythonosc import osc_server

        disp = osc_dispatcher.Dispatcher()
        disp.map(self.OSC_ADDRESS, self._on_pose)

        self._server = osc_server.ThreadingOSCUDPServer((self.host, self.port), disp)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="LivePoseReceiver",
            daemon=True,
        )
        self._thread.start()
        self._started = True
        logger.info(f"LivePoseReceiver listening on {self.host}:{self.port}")

    def stop(self) -> None:
        if not self._started:
            return
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        self._server = None
        self._thread = None
        self._started = False
        logger.info("LivePoseReceiver stopped")

    def _on_pose(self, _addr: str, *args) -> None:
        if len(args) != self.EXPECTED_ARG_COUNT:
            logger.warning(
                f"OSC arg 개수 불일치: 기대={self.EXPECTED_ARG_COUNT}, 실제={len(args)}"
            )
            return

        ts = float(args[0])
        try:
            flat = np.asarray(args[1:], dtype=np.float32)
            landmarks = flat.reshape(N_LANDMARKS, 3)
        except Exception as e:
            logger.warning(f"OSC 페이로드 파싱 실패: {e}")
            return

        with self._lock:
            self._sequence += 1
            self._latest = PoseSnapshot(
                landmarks=landmarks,
                timestamp=ts,
                received_at=time.monotonic(),
                sequence=self._sequence,
            )

    def get_latest(self) -> Optional[PoseSnapshot]:
        """가장 최근 수신 스냅샷. 아직 수신 이력이 없으면 None."""
        with self._lock:
            return self._latest

    def get_latest_fresh(self, max_age: float = 0.5) -> Optional[PoseSnapshot]:
        """max_age 초 이내 수신된 스냅샷만. stale이면 None.

        렌더 루프에서 sender 프로세스가 죽었거나 카메라가 사라졌을 때
        마지막 자세로 얼어붙는 대신 idle 처리 하고 싶을 때 사용.
        """
        snap = self.get_latest()
        if snap is None:
            return None
        if (time.monotonic() - snap.received_at) > max_age:
            return None
        return snap

    def __enter__(self) -> "LivePoseReceiver":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def _self_test() -> None:
    """Sender 없이 receiver만 수동 테스트: 별도 스레드에서 fake OSC 전송."""
    from pythonosc.udp_client import SimpleUDPClient

    port = 9765
    with LivePoseReceiver(port=port) as rx:
        client = SimpleUDPClient("127.0.0.1", port)
        for i in range(10):
            payload: list = [float(time.time())]
            lm = np.random.rand(N_LANDMARKS, 3).astype(np.float32) * 0.1
            payload.extend(lm.flatten().tolist())
            client.send_message(LivePoseReceiver.OSC_ADDRESS, payload)
            time.sleep(0.02)

        time.sleep(0.1)  # 마지막 메시지가 도달할 때까지 여유
        snap = rx.get_latest()
        assert snap is not None, "스냅샷 미수신"
        assert snap.landmarks.shape == (N_LANDMARKS, 3)
        assert snap.sequence == 10
        print(f"OK: 10 frames received, latest seq={snap.sequence}, "
              f"landmark[0]={snap.landmarks[0]}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _self_test()
