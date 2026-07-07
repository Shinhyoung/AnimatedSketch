"""M4 integration test용 mock OSC sender.

실제 카메라 대신 절차적으로 흔들리는 T-pose 랜드마크를 60fps로 브로드캐스트.
GLFW 창에서 캐릭터의 팔이 정말 움직이는지 육안 확인.

사용:
    python tests/mock_pose_sender.py --port 9000 --duration 30
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--duration", type=float, default=30.0, help="총 송신 시간(초)")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from pipeline.live_pose_receiver import LivePoseReceiver

    from pythonosc.udp_client import SimpleUDPClient
    client = SimpleUDPClient(args.host, args.port)

    interval = 1.0 / args.fps
    t0 = time.monotonic()
    n = 0
    while (time.monotonic() - t0) < args.duration:
        t = time.monotonic() - t0
        # T-pose 근사 + 팔에 사인파 흔들림
        lm = np.zeros((33, 3), dtype=np.float32)
        arm_wave = 0.30 * math.sin(2 * math.pi * 0.5 * t)  # ±30cm 진폭, 0.5Hz

        # 몸통·머리는 고정
        lm[0] = [0.0, 1.55, 0.0]  # NOSE
        lm[11] = [0.20, 1.40, 0.0]   # LEFT_SHOULDER (character-left)
        lm[12] = [-0.20, 1.40, 0.0]  # RIGHT_SHOULDER
        # 팔꿈치·손목: shoulder에서 바깥으로 뻗은 상태에서 위아래 흔들림
        lm[13] = [0.45, 1.40 + arm_wave, 0.0]  # LEFT_ELBOW
        lm[14] = [-0.45, 1.40 - arm_wave, 0.0]  # RIGHT_ELBOW (반대방향)
        lm[15] = [0.70, 1.40 + arm_wave * 1.5, 0.0]  # LEFT_WRIST
        lm[16] = [-0.70, 1.40 - arm_wave * 1.5, 0.0]  # RIGHT_WRIST
        lm[19] = [0.75, 1.40 + arm_wave * 1.5, 0.0]  # LEFT_INDEX
        lm[20] = [-0.75, 1.40 - arm_wave * 1.5, 0.0]  # RIGHT_INDEX
        # 하체 고정
        lm[23] = [0.10, 0.90, 0.0]  # LEFT_HIP
        lm[24] = [-0.10, 0.90, 0.0]  # RIGHT_HIP
        lm[25] = [0.10, 0.45, 0.0]
        lm[26] = [-0.10, 0.45, 0.0]
        lm[27] = [0.10, 0.05, 0.0]
        lm[28] = [-0.10, 0.05, 0.0]
        lm[31] = [0.10, 0.02, 0.15]
        lm[32] = [-0.10, 0.02, 0.15]

        payload: list = [float(time.time())]
        payload.extend(lm.flatten().tolist())
        client.send_message(LivePoseReceiver.OSC_ADDRESS, payload)
        n += 1

        # 다음 프레임까지 슬립
        next_t = t0 + n * interval
        sleep_dur = next_t - time.monotonic()
        if sleep_dur > 0:
            time.sleep(sleep_dur)

    print(f"mock sender 종료: 전송 {n}프레임, 평균 {n / args.duration:.1f}fps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
