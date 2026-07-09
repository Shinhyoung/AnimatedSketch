"""YOLO COCO 17 keypoint → MediaPipe 33 world-landmark 근사 변환.

목적: 기존 `bvh_writer.build_bvh_string(landmarks_33x3, fps)` 파이프라인을
COCO 17 스켈레톤을 쓰는 YOLO-pose 출력에도 그대로 재사용하기 위함.

좌표계 매핑:
  YOLO는 pixel 좌표 (x_right, y_down). MediaPipe world는 미터 단위 (x_subject-left,
  y_down, z_away_from_camera), 원점은 힙 중앙.

  1. 힙 중앙(COCO 11, 12의 중점)을 원점으로 이동
  2. person bbox 세로 길이를 1.7m로 가정하고 스케일링 (픽셀 → 근사 미터)
  3. z = 0 (YOLO는 깊이 정보 없음)

결과의 y 부호는 MediaPipe와 동일 (양쪽 다 +Y=down). bvh_writer 내부의 y-flip 그대로 동작.

부정확한 부분:
  - z=0이므로 몸통 회전(양쪽으로 도는 동작)은 반영 안 됨
  - 손끝(MP 19,20)은 wrist에서 elbow 반대 방향으로 30% 외삽 (실제 손끝과 다를 수 있음)
  - 발끝(MP 31,32)은 ankle에서 knee 반대 방향으로 30% 외삽
  - 얼굴 세부(MP 1,3,4,6,9,10)와 손가락(MP 17,18,21,22)은 이웃 랜드마크로 복사 (BVH writer는 이 값을 사용하지 않음)
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


# COCO 17 → MediaPipe 33 인덱스 매핑 (직접 대응 가능한 것만)
_COCO_TO_MP = {
    0: 0,    # nose
    1: 2,    # left_eye         → LEFT_EYE
    2: 5,    # right_eye        → RIGHT_EYE
    3: 7,    # left_ear
    4: 8,    # right_ear
    5: 11,   # left_shoulder
    6: 12,   # right_shoulder
    7: 13,   # left_elbow
    8: 14,   # right_elbow
    9: 15,   # left_wrist
    10: 16,  # right_wrist
    11: 23,  # left_hip
    12: 24,  # right_hip
    13: 25,  # left_knee
    14: 26,  # right_knee
    15: 27,  # left_ankle
    16: 28,  # right_ankle
}

# BVH writer가 필요로 하는 MP 인덱스 (참고용):
#   0, 11-16, 19-20, 23-28, 31-32
# 나머지(1-10, 17-18, 21-22, 29-30)는 이웃 값 복사로 만족.


ASSUMED_BODY_HEIGHT_M = 1.7  # bbox 세로 = 이 값에 대응

# 해부학적 정적 Z 오프셋 (미터).
#
# MediaPipe world 컨벤션에서 z가 작을수록 카메라에 가깝다("in front").
# 카메라 정면을 향한 사람 기준으로:
#   - 팔·손·머리는 몸통보다 약간 앞
#   - 몸통(hips, torso 부위)은 기준
#   - 다리는 몸통과 비슷하거나 살짝 뒤
#
# 값 자체는 작지만(수 cm), depth-tie 를 깨서 z-order 깜박임을 방지하기에 충분.
# 실제 RealSense depth 를 쓰면 이 상수를 대체할 수 있음.
_STATIC_Z_BY_MP: Dict[int, float] = {
    0: -0.04,   # NOSE (약간 앞)
    1: -0.04,   # LEFT_EYE_INNER
    2: -0.04,   # LEFT_EYE
    3: -0.04,   # LEFT_EYE_OUTER
    4: -0.04,   # RIGHT_EYE_INNER
    5: -0.04,   # RIGHT_EYE
    6: -0.04,   # RIGHT_EYE_OUTER
    7: -0.03,   # LEFT_EAR (귀는 약간 옆이라 nose보단 뒤)
    8: -0.03,   # RIGHT_EAR
    9: -0.03,   # MOUTH_LEFT
    10: -0.03,  # MOUTH_RIGHT
    11: 0.0,    # LEFT_SHOULDER (기준)
    12: 0.0,    # RIGHT_SHOULDER
    13: -0.03,  # LEFT_ELBOW (팔이 몸 앞)
    14: -0.03,  # RIGHT_ELBOW
    15: -0.06,  # LEFT_WRIST (손목 더 앞)
    16: -0.06,  # RIGHT_WRIST
    17: -0.07,  # LEFT_PINKY
    18: -0.07,  # RIGHT_PINKY
    19: -0.08,  # LEFT_INDEX (손끝 가장 앞)
    20: -0.08,  # RIGHT_INDEX
    21: -0.07,  # LEFT_THUMB
    22: -0.07,  # RIGHT_THUMB
    23: 0.02,   # LEFT_HIP (몸통보다 약간 뒤)
    24: 0.02,   # RIGHT_HIP
    25: 0.01,   # LEFT_KNEE (다리는 약간 뒤)
    26: 0.01,   # RIGHT_KNEE
    27: 0.0,    # LEFT_ANKLE
    28: 0.0,    # RIGHT_ANKLE
    29: 0.0,    # LEFT_HEEL (뒷꿈치는 오히려 뒤여야 하지만 depth 순위에 영향 미미)
    30: 0.0,    # RIGHT_HEEL
    31: -0.02,  # LEFT_FOOT_INDEX (발끝 살짝 앞)
    32: -0.02,  # RIGHT_FOOT_INDEX
}


def coco17_to_mp33(
    keypoints_xy_px: np.ndarray,
    bbox_pixels: Sequence[float],
    *,
    body_height_m: float = ASSUMED_BODY_HEIGHT_M,
    keypoints_z_m: Optional[np.ndarray] = None,
) -> np.ndarray:
    """(17, 2) 픽셀 좌표 + person bbox → (33, 3) MediaPipe-호환 world 배열.

    Args:
        keypoints_xy_px: shape (17, 2), YOLO COCO 17 픽셀 좌표.
        bbox_pixels: (x1, y1, x2, y2) YOLO person bbox 픽셀 좌표.
        body_height_m: bbox 세로에 매핑할 실제 몸 높이 (기본 1.7m).
        keypoints_z_m: shape (17,), RealSense depth (m). None 또는 모두 0이면
            해부학적 정적 z 오프셋 fallback 사용. NaN 요소도 fallback 이 적용됨.

    Returns:
        (33, 3) float32 배열. bvh_writer가 기대하는 MediaPipe world 좌표계.
    """
    if keypoints_xy_px.shape != (17, 2):
        raise ValueError(f"shape (17, 2) 필요, 실제 {keypoints_xy_px.shape}")

    x1, y1, x2, y2 = bbox_pixels
    bbox_h = max(float(y2 - y1), 1.0)
    scale = body_height_m / bbox_h  # 1 픽셀 = scale 미터

    # 힙 중앙을 원점으로
    mid_hip = (keypoints_xy_px[11] + keypoints_xy_px[12]) * 0.5
    kp_m = (keypoints_xy_px.astype(np.float32) - mid_hip.astype(np.float32)) * scale

    out = np.zeros((33, 3), dtype=np.float32)
    for coco_idx, mp_idx in _COCO_TO_MP.items():
        out[mp_idx, 0] = kp_m[coco_idx, 0]
        out[mp_idx, 1] = kp_m[coco_idx, 1]
        # z 는 아래에서 정적 오프셋으로 채움

    # 손끝 근사: wrist에서 elbow 반대 방향으로 외삽
    # LeftHand target = MP_LEFT_INDEX(19), RightHand = MP_RIGHT_INDEX(20)
    out[19] = out[15] + (out[15] - out[13]) * 0.3
    out[20] = out[16] + (out[16] - out[14]) * 0.3

    # 발끝 근사: ankle에서 knee 반대 방향으로 외삽
    # LeftToeBase target = MP_LEFT_FOOT_INDEX(31), RightToeBase = 32
    out[31] = out[27] + (out[27] - out[25]) * 0.3
    out[32] = out[28] + (out[28] - out[26]) * 0.3

    # bvh_writer가 참조하지 않는 얼굴 세부·손가락은 이웃 값 복사 (0으로 두면 근처에 있는 착각을 줄 수 있음)
    for i, ref in ((1, 2), (3, 2), (4, 5), (6, 5), (9, 0), (10, 0),
                    (17, 15), (18, 16), (21, 15), (22, 16), (29, 27), (30, 28)):
        out[i] = out[ref]

    # z 채우기: 실 depth 가 유효한 조인트는 depth 사용, 그 외는 정적 heuristic.
    #
    # RealSense depth 는 카메라로부터 거리(m). MediaPipe world convention 은
    # "smaller z = closer to camera", 원점은 힙 중앙. 따라서:
    #   mp_z = camera_z - mid_hip_camera_z
    # bvh_writer 는 mp_z 를 -100 배 해서 BVH 의 +Z 로 두므로 신호 방향이 맞음.
    use_real = False
    hip_ref_z = float("nan")
    if keypoints_z_m is not None and keypoints_z_m.shape == (17,):
        # COCO index 11 (left_hip) & 12 (right_hip) 의 depth 유효 여부 확인
        z11 = float(keypoints_z_m[11])
        z12 = float(keypoints_z_m[12])
        valid_hips = []
        if not np.isnan(z11) and z11 > 0.05:
            valid_hips.append(z11)
        if not np.isnan(z12) and z12 > 0.05:
            valid_hips.append(z12)
        if valid_hips:
            hip_ref_z = float(np.mean(valid_hips))
            use_real = True

    for coco_idx, mp_idx in _COCO_TO_MP.items():
        z_off = _STATIC_Z_BY_MP.get(mp_idx, 0.0)
        if use_real:
            zv = float(keypoints_z_m[coco_idx])
            if not np.isnan(zv) and zv > 0.05:
                out[mp_idx, 2] = zv - hip_ref_z  # hip-center
                continue
        out[mp_idx, 2] = z_off  # fallback

    # 손끝/발끝 근사 조인트 z 는 이웃(WRIST/ANKLE)에 정적 오프셋 추가
    # MP 19,20 (LEFT/RIGHT_INDEX) — 이미 위 근사에서 xy는 채워짐. z 만 갱신.
    for mp_idx, ref_mp, delta in ((19, 15, -0.02), (20, 16, -0.02),
                                    (31, 27, -0.02), (32, 28, -0.02)):
        out[mp_idx, 2] = out[ref_mp, 2] + delta

    # 얼굴/손가락 세부 (bvh_writer 미사용) — 이웃 값 복사만.
    for i, ref in ((1, 2), (3, 2), (4, 5), (6, 5), (9, 0), (10, 0),
                    (17, 15), (18, 16), (21, 15), (22, 16), (29, 27), (30, 28)):
        out[i, 2] = out[ref, 2]

    return out


def coco17_sequence_to_mp33(
    seq_xy_px: np.ndarray,
    bboxes: np.ndarray,
    *,
    body_height_m: float = ASSUMED_BODY_HEIGHT_M,
) -> np.ndarray:
    """시퀀스 버전: shape (T, 17, 2) + (T, 4) → (T, 33, 3)."""
    if seq_xy_px.ndim != 3 or seq_xy_px.shape[1:] != (17, 2):
        raise ValueError(f"seq shape (T, 17, 2) 필요, 실제 {seq_xy_px.shape}")
    T = seq_xy_px.shape[0]
    if bboxes.shape != (T, 4):
        raise ValueError(f"bboxes shape ({T}, 4) 필요, 실제 {bboxes.shape}")
    out = np.zeros((T, 33, 3), dtype=np.float32)
    for t in range(T):
        out[t] = coco17_to_mp33(seq_xy_px[t], bboxes[t], body_height_m=body_height_m)
    return out
