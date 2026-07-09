"""M5 스모크: COCO 17 픽셀 좌표 → MP 33 → build_bvh_string → BVH → Retargeter 왕복.

목적:
    1. coco17_to_mp33 가 (33, 3) 배열을 생성하고 필수 인덱스가 유효한 값인지
    2. build_bvh_string 이 문자열을 만들 수 있는지
    3. Retargeter 초기화가 크래시 없이 통과하고 char_joint_to_orientation 이
       프레임 0 위치에서 non-NaN 값을 갖는지
    4. 서로 다른 두 pose를 넣으면 orient 값이 유의미하게 다른지
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "AnimatedDrawings"))

from pipeline.coco17_to_mp33 import coco17_to_mp33
from pipeline.bvh_writer import build_bvh_string
from animated_drawings.config import MotionConfig, RetargetConfig
from animated_drawings.model.retargeter import Retargeter


def _neutral_stand(bbox_h: float = 480.0) -> np.ndarray:
    """대략 프레임 중앙에 서 있는 자세. COCO 17."""
    # 이미지 좌표 (320, y) 세로축. bbox는 (240, 60, 400, 60+480)로 가정.
    cx = 320.0
    kp = np.zeros((17, 2), dtype=np.float32)
    # nose
    kp[0] = [cx,        60.0 + 0.10 * bbox_h]
    # eyes
    kp[1] = [cx - 12,   60.0 + 0.09 * bbox_h]
    kp[2] = [cx + 12,   60.0 + 0.09 * bbox_h]
    # ears
    kp[3] = [cx - 20,   60.0 + 0.11 * bbox_h]
    kp[4] = [cx + 20,   60.0 + 0.11 * bbox_h]
    # shoulders
    kp[5] = [cx + 30,   60.0 + 0.22 * bbox_h]
    kp[6] = [cx - 30,   60.0 + 0.22 * bbox_h]
    # elbows
    kp[7] = [cx + 55,   60.0 + 0.40 * bbox_h]
    kp[8] = [cx - 55,   60.0 + 0.40 * bbox_h]
    # wrists
    kp[9] = [cx + 65,   60.0 + 0.55 * bbox_h]
    kp[10] = [cx - 65,  60.0 + 0.55 * bbox_h]
    # hips
    kp[11] = [cx + 20,  60.0 + 0.55 * bbox_h]
    kp[12] = [cx - 20,  60.0 + 0.55 * bbox_h]
    # knees
    kp[13] = [cx + 22,  60.0 + 0.75 * bbox_h]
    kp[14] = [cx - 22,  60.0 + 0.75 * bbox_h]
    # ankles
    kp[15] = [cx + 22,  60.0 + 0.95 * bbox_h]
    kp[16] = [cx - 22,  60.0 + 0.95 * bbox_h]
    return kp


def _arms_up() -> np.ndarray:
    """양팔을 위로 든 자세."""
    kp = _neutral_stand()
    # elbow → shoulder 위쪽으로
    kp[7] = [kp[7, 0],  kp[5, 1] - 60.0]
    kp[8] = [kp[8, 0],  kp[6, 1] - 60.0]
    # wrist → 더 위로
    kp[9] = [kp[9, 0],  kp[5, 1] - 120.0]
    kp[10] = [kp[10, 0], kp[6, 1] - 120.0]
    return kp


def test_conversion_shape() -> None:
    kp = _neutral_stand()
    bbox = (240.0, 60.0, 400.0, 540.0)  # (x1, y1, x2, y2), h=480
    mp = coco17_to_mp33(kp, bbox)
    assert mp.shape == (33, 3)
    # 필수 인덱스가 논-제로 (힙은 원점이라 예외)
    for idx in (0, 11, 12, 13, 14, 15, 16, 19, 20, 25, 26, 27, 28, 31, 32):
        assert np.isfinite(mp[idx]).all(), f"MP {idx} has non-finite"


def test_retargeter_roundtrip() -> None:
    """실제 BVH 파이프라인이 두 자세 사이에 orient 변화를 만드는지."""
    bbox = (240.0, 60.0, 400.0, 540.0)

    mp_neutral = coco17_to_mp33(_neutral_stand(), bbox)
    mp_arms_up = coco17_to_mp33(_arms_up(), bbox)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 시드 BVH: 실제 녹화 데이터 1프레임 (M4에서 이미 검증된 패턴 재활용)
        recorded = sorted(ROOT.glob("output/*/custom_motion.bvh"), reverse=True)
        if not recorded:
            print("SKIP: recorded custom_motion.bvh 미존재")
            return
        seed_lines = recorded[0].read_text(encoding="utf-8").splitlines()
        motion_idx = seed_lines.index("MOTION")
        seed_1f = seed_lines[:motion_idx + 1] + [
            "Frames: 1", seed_lines[motion_idx + 2], seed_lines[motion_idx + 3]
        ]
        seed_path = td_p / "seed.bvh"
        seed_path.write_text("\n".join(seed_1f) + "\n", encoding="utf-8")

        motion_cfg_path = td_p / "motion.yaml"
        motion_cfg_path.write_text(yaml.safe_dump({
            "filepath": str(seed_path),
            "start_frame_idx": 0,
            "end_frame_idx": 1,
            "groundplane_joint": "LeftFoot",
            "forward_perp_joint_vectors": [
                ["LeftShoulder", "RightShoulder"],
                ["LeftUpLeg", "RightUpLeg"],
            ],
            "scale": 0.005,
            "up": "+y",
        }), encoding="utf-8")
        motion_cfg = MotionConfig(str(motion_cfg_path))
        retarget_cfg = RetargetConfig(str(
            ROOT / "AnimatedDrawings" / "examples" / "config" / "retarget" / "mixamo_fff.yaml"
        ))
        r = Retargeter(motion_cfg, retarget_cfg)
        cbro = retarget_cfg.char_bvh_root_offset
        r.scale_root_positions_for_character(
            1.0, cbro['bvh_projection_bodypart_group_for_offset']
        )
        for cj, (p, d) in retarget_cfg.char_joint_bvh_joints_mapping.items():
            r.compute_orientations(p, d, cj)

        # neutral 적용
        r.update_from_live_landmarks(mp_neutral)
        neutral_orient = {k: float(v[0]) for k, v in r.char_joint_to_orientation.items()}

        # arms_up 적용
        r.update_from_live_landmarks(mp_arms_up)
        armsup_orient = {k: float(v[0]) for k, v in r.char_joint_to_orientation.items()}

        span_le = abs(armsup_orient['left_elbow'] - neutral_orient['left_elbow'])
        span_re = abs(armsup_orient['right_elbow'] - neutral_orient['right_elbow'])
        print(
            f"[coco17_smoke] left_elbow: neutral={neutral_orient['left_elbow']:.1f} "
            f"→ arms_up={armsup_orient['left_elbow']:.1f} (Δ={span_le:.1f}°)"
        )
        print(
            f"[coco17_smoke] right_elbow: neutral={neutral_orient['right_elbow']:.1f} "
            f"→ arms_up={armsup_orient['right_elbow']:.1f} (Δ={span_re:.1f}°)"
        )

        max_span = max(span_le, span_re)
        assert not np.isnan(max_span)
        assert max_span > 20.0, (
            f"팔을 들었는데도 elbow orient 변화 미미 (max={max_span:.1f}°)"
        )
        print("OK: coco17_to_mp33 → BVH pipeline 통과")


if __name__ == "__main__":
    test_conversion_shape()
    print("shape OK")
    test_retargeter_roundtrip()
