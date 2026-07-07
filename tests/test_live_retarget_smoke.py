"""Smoke test: OSC receiver + Retargeter live update loop (GLFW 없이).

목적: LiveStreamController의 렌더 부분을 제외한 파이프라인이 초당 30번
Retargeter를 재계산할 수 있고, get_retargeted_frame_data가 매번 신선한
값을 돌려주는지 확인. 실제 창을 띄우는 M5는 D455 연결 후에 검증.
"""

from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "AnimatedDrawings"))


def _seed_landmarks() -> np.ndarray:
    """비대칭 rest pose. skeleton_fwd 계산 안정성을 위해 팔은 자연스럽게 아래로."""
    lm = np.zeros((33, 3), dtype=np.float32)
    lm[0] = [0.0, 1.55, 0.05]
    lm[11] = [0.20, 1.40, 0.02]
    lm[12] = [-0.20, 1.40, 0.02]
    lm[13] = [0.30, 1.10, 0.10]
    lm[14] = [-0.30, 1.10, 0.10]
    lm[15] = [0.30, 0.80, 0.15]
    lm[16] = [-0.30, 0.80, 0.15]
    lm[19] = [0.30, 0.75, 0.18]
    lm[20] = [-0.30, 0.75, 0.18]
    lm[23] = [0.10, 0.90, 0.0]
    lm[24] = [-0.10, 0.90, 0.0]
    lm[25] = [0.11, 0.48, 0.01]
    lm[26] = [-0.11, 0.48, 0.01]
    lm[27] = [0.10, 0.08, 0.0]
    lm[28] = [-0.10, 0.08, 0.0]
    lm[31] = [0.11, 0.02, 0.18]
    lm[32] = [-0.11, 0.02, 0.18]
    return lm


def main() -> int:
    from pipeline.bvh_writer import build_bvh_string
    from animated_drawings.config import MotionConfig, RetargetConfig
    from animated_drawings.model.retargeter import Retargeter
    from pipeline.live_pose_receiver import LivePoseReceiver

    port = 9876

    # 1) 임시 seed BVH: 대칭 T-pose는 skeleton_fwd 계산 NaN을 유발하므로
    #    프로젝트 내 recorded BVH의 1프레임 슬라이스를 사용.
    recorded = sorted(ROOT.glob("output/*/custom_motion.bvh"), reverse=True)
    if not recorded:
        print("SKIP: seed용 recorded BVH가 없음 (output/*/custom_motion.bvh)")
        return 0
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bvh_path = td_p / "seed.bvh"
        seed_source_lines = recorded[0].read_text(encoding="utf-8").splitlines()
        motion_idx = seed_source_lines.index("MOTION")
        header = seed_source_lines[:motion_idx + 1]
        frame_time_line = seed_source_lines[motion_idx + 2]
        first_frame_line = seed_source_lines[motion_idx + 3]
        bvh_path.write_text(
            "\n".join(header + ["Frames: 1", frame_time_line, first_frame_line]) + "\n",
            encoding="utf-8",
        )
        seed = _seed_landmarks()  # for sender to broadcast

        motion_yaml = {
            "filepath": str(bvh_path),
            "start_frame_idx": 0,
            "end_frame_idx": 1,
            "groundplane_joint": "LeftFoot",
            "forward_perp_joint_vectors": [
                ["LeftShoulder", "RightShoulder"],
                ["LeftUpLeg", "RightUpLeg"],
            ],
            "scale": 0.025,
            "up": "+z",
        }
        motion_cfg_path = td_p / "motion.yaml"
        motion_cfg_path.write_text(yaml.safe_dump(motion_yaml), encoding="utf-8")
        motion_cfg = MotionConfig(str(motion_cfg_path))

        # 2) mixamo_fff retarget cfg
        retarget_path = ROOT / "AnimatedDrawings" / "examples" / "config" / "retarget" / "mixamo_fff.yaml"
        retarget_cfg = RetargetConfig(str(retarget_path))

        # 3) Retargeter 초기화
        retargeter = Retargeter(motion_cfg, retarget_cfg)

        # AnimatedDrawing 없이 라이브 업데이트 후 replay하려면
        # scale과 char-joint mapping을 흉내내야 한다. 리타겟 cfg의 mapping을 그대로 사용.
        # 실제 char_bvh_root_offset 계산은 char rig가 있어야 하지만 여기선 임의 스케일 1.0 사용.
        char_bvh_root_offset = retarget_cfg.char_bvh_root_offset
        bodypart_group = char_bvh_root_offset['bvh_projection_bodypart_group_for_offset']
        retargeter.scale_root_positions_for_character(1.0, bodypart_group)
        for char_joint_name, (bvh_prox, bvh_dist) in retarget_cfg.char_joint_bvh_joints_mapping.items():
            retargeter.compute_orientations(bvh_prox, bvh_dist, char_joint_name)

        # 관찰 대상: left_elbow는 팔의 y 좌표 변화에 direct dependency
        watch_key = "left_elbow"
        assert watch_key in retargeter.char_joint_to_orientation, (
            f"expected {watch_key} in mapping. keys={list(retargeter.char_joint_to_orientation)[:5]}"
        )
        print(f"[smoke] watching orient[{watch_key}]")

        # 4) OSC receiver 기동
        receiver = LivePoseReceiver(port=port)
        receiver.start()

        # 5) sender 스레드: 흔들리는 팔 랜드마크
        from pythonosc.udp_client import SimpleUDPClient
        stop_evt = threading.Event()

        def sender_loop():
            client = SimpleUDPClient("127.0.0.1", port)
            t0 = time.monotonic()
            n = 0
            while not stop_evt.is_set():
                t = time.monotonic() - t0
                lm = seed.copy()
                # 팔꿈치를 축으로 손목을 위아래로 크게 회전시켜 elbow-to-wrist 벡터
                # 방향이 프레임마다 변하도록. (팔꿈치는 고정)
                phase = 2 * math.pi * 0.5 * t
                lm[15, 1] = 0.5 + 0.5 * math.sin(phase)  # left wrist y: 0 ~ 1
                lm[15, 0] = 0.30 + 0.15 * math.cos(phase)  # x도 흔들어
                lm[19] = lm[15] + np.array([0.0, 0.0, 0.05], dtype=np.float32)  # index 는 wrist 근처
                payload = [float(time.time()), *lm.flatten().tolist()]
                client.send_message(LivePoseReceiver.OSC_ADDRESS, payload)
                n += 1
                time.sleep(1 / 30)
            print(f"[smoke] sender sent {n} frames")

        t = threading.Thread(target=sender_loop, daemon=True)
        t.start()

        # 6) 3초간 receiver에서 스냅샷을 풀 → Retargeter 업데이트 → orient 변화 확인
        t_end = time.monotonic() + 3.0
        applied = 0
        last_seq = -1
        observed: list = []
        while time.monotonic() < t_end:
            snap = receiver.get_latest_fresh(max_age=1.0)
            if snap is not None and snap.sequence != last_seq:
                last_seq = snap.sequence
                retargeter.update_from_live_landmarks(snap.landmarks)
                observed.append(float(retargeter.char_joint_to_orientation[watch_key][0]))
                applied += 1
            time.sleep(1 / 60)

        stop_evt.set()
        t.join(timeout=1.0)
        receiver.stop()

        arr = np.array(observed, dtype=np.float64)
        arr = arr[~np.isnan(arr)]
        span = float(arr.max() - arr.min()) if arr.size >= 2 else 0.0
        print(f"[smoke] applied {applied} updates in 3s "
              f"(~{applied/3:.1f} fps). orient[{watch_key}] span={span:.3f}° "
              f"({arr.size} non-nan samples)")

        assert applied > 20, f"live update rate too low: {applied} in 3s"
        assert span > 1.0, (
            f"orient[{watch_key}] did not vary (span={span:.3f}°) — "
            "live update may not be propagating"
        )
        print("OK: live retarget smoke test passed")
        return 0


if __name__ == "__main__":
    sys.exit(main())
