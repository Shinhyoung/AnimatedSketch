"""MediaPipe BlazePose 3D landmarks → Mixamo-named BVH 변환기.

생성된 BVH는 AnimatedDrawings의 `mixamo_fff` retarget 설정과 호환된다.

좌표계
------
출력 BVH:
  +X = character-left (피사체 기준 왼쪽)
  +Y = up
  +Z = **카메라(viewer) 쪽 = "in front"**
       AnimatedDrawings 가 큰 X(=회전 후 우리 +Z)인 본을 앞에 렌더하기 때문.
  단위: cm

회전
----
모든 회전 채널은 ``Yrotation Xrotation Zrotation`` (rokoko/jesse_dance 와 동일).
AnimatedDrawings의 Quaternions.from_euler_angles는 axis order 'yxz'를
right-to-left로 적용하므로 scipy intrinsic 'YXZ' 와 호환된다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------- MediaPipe BlazePose landmark indices --------------------------
MP_NOSE = 0
MP_LEFT_SHOULDER = 11
MP_RIGHT_SHOULDER = 12
MP_LEFT_ELBOW = 13
MP_RIGHT_ELBOW = 14
MP_LEFT_WRIST = 15
MP_RIGHT_WRIST = 16
MP_LEFT_INDEX = 19
MP_RIGHT_INDEX = 20
MP_LEFT_HIP = 23
MP_RIGHT_HIP = 24
MP_LEFT_KNEE = 25
MP_RIGHT_KNEE = 26
MP_LEFT_ANKLE = 27
MP_RIGHT_ANKLE = 28
MP_LEFT_FOOT_INDEX = 31
MP_RIGHT_FOOT_INDEX = 32


# ---------- 스켈레톤 정의 (T-pose rest, units: cm) ----------------------
@dataclass
class JointDef:
    name: str
    offset: Tuple[float, float, float]
    children: List["JointDef"] = field(default_factory=list)
    end_site_offset: Optional[Tuple[float, float, float]] = None
    is_root: bool = False
    # 이 조인트의 회전을 결정할 때 어떤 로직을 사용할지
    rot_kind: str = "swing"  # "swing" | "trunk" | "leaf"
    # swing 회전 시 가리킬 자식 이름. None이면 첫 번째 자식.
    primary_child: Optional[str] = None

    def all_joints(self) -> List["JointDef"]:
        out = [self]
        for c in self.children:
            out.extend(c.all_joints())
        return out


def _build_mixamo_skeleton() -> JointDef:
    """캐릭터-왼쪽=+X, 위=+Y, 앞=+Z. T-pose rest. cm 단위."""
    # 적당한 인체 비례 (성인 평균에 가깝게)
    HIP_HALF_WIDTH = 10.0
    THIGH_LEN = 45.0
    SHIN_LEN = 45.0
    FOOT_FORWARD = 15.0  # ankle → toe (앞 방향)
    SPINE_LEN = 18.0
    SPINE2_LEN = 22.0
    NECK_LEN = 8.0
    HEAD_LEN = 10.0
    SHOULDER_HALF_WIDTH = 18.0
    SHOULDER_DROP = 2.0  # spine2 → shoulder는 살짝 아래로
    UPPER_ARM = 28.0
    FOREARM = 26.0
    HAND = 9.0
    INDEX_STUB = 6.0

    # 왼팔
    left_arm = JointDef(
        name="LeftArm",
        offset=(UPPER_ARM, 0, 0),
        rot_kind="swing",
        children=[
            JointDef(
                name="LeftForeArm",
                offset=(FOREARM, 0, 0),
                rot_kind="swing",
                children=[
                    JointDef(
                        name="LeftHand",
                        offset=(HAND, 0, 0),
                        rot_kind="swing",
                        children=[
                            JointDef(
                                name="LeftInHandIndex",
                                offset=(INDEX_STUB, 0, 0),
                                rot_kind="leaf",
                                end_site_offset=(INDEX_STUB * 0.5, 0, 0),
                            )
                        ],
                    )
                ],
            )
        ],
    )

    # 오른팔
    right_arm = JointDef(
        name="RightArm",
        offset=(-UPPER_ARM, 0, 0),
        rot_kind="swing",
        children=[
            JointDef(
                name="RightForeArm",
                offset=(-FOREARM, 0, 0),
                rot_kind="swing",
                children=[
                    JointDef(
                        name="RightHand",
                        offset=(-HAND, 0, 0),
                        rot_kind="swing",
                        children=[
                            JointDef(
                                name="RightInHandIndex",
                                offset=(-INDEX_STUB, 0, 0),
                                rot_kind="leaf",
                                end_site_offset=(-INDEX_STUB * 0.5, 0, 0),
                            )
                        ],
                    )
                ],
            )
        ],
    )

    spine2 = JointDef(
        name="Spine2",
        offset=(0, SPINE2_LEN, 0),
        rot_kind="trunk",
        primary_child="Head",
        children=[
            JointDef(
                name="Head",
                offset=(0, NECK_LEN, 0),
                rot_kind="leaf",  # 머리는 코 방향 swing 으로 세팅
                end_site_offset=(0, HEAD_LEN, 0),
            ),
            JointDef(
                name="LeftShoulder",
                offset=(SHOULDER_HALF_WIDTH, -SHOULDER_DROP, 0),
                rot_kind="swing",
                children=[left_arm],
            ),
            JointDef(
                name="RightShoulder",
                offset=(-SHOULDER_HALF_WIDTH, -SHOULDER_DROP, 0),
                rot_kind="swing",
                children=[right_arm],
            ),
        ],
    )

    spine = JointDef(
        name="Spine",
        offset=(0, SPINE_LEN, 0),
        rot_kind="trunk",
        primary_child="Spine2",
        children=[spine2],
    )

    # 다리
    left_leg = JointDef(
        name="LeftUpLeg",
        offset=(HIP_HALF_WIDTH, 0, 0),
        rot_kind="swing",
        children=[
            JointDef(
                name="LeftLeg",
                offset=(0, -THIGH_LEN, 0),
                rot_kind="swing",
                children=[
                    JointDef(
                        name="LeftFoot",
                        offset=(0, -SHIN_LEN, 0),
                        rot_kind="swing",
                        children=[
                            JointDef(
                                name="LeftToeBase",
                                offset=(0, 0, FOOT_FORWARD),
                                rot_kind="leaf",
                                end_site_offset=(0, 0, FOOT_FORWARD * 0.5),
                            )
                        ],
                    )
                ],
            )
        ],
    )

    right_leg = JointDef(
        name="RightUpLeg",
        offset=(-HIP_HALF_WIDTH, 0, 0),
        rot_kind="swing",
        children=[
            JointDef(
                name="RightLeg",
                offset=(0, -THIGH_LEN, 0),
                rot_kind="swing",
                children=[
                    JointDef(
                        name="RightFoot",
                        offset=(0, -SHIN_LEN, 0),
                        rot_kind="swing",
                        children=[
                            JointDef(
                                name="RightToeBase",
                                offset=(0, 0, FOOT_FORWARD),
                                rot_kind="leaf",
                                end_site_offset=(0, 0, FOOT_FORWARD * 0.5),
                            )
                        ],
                    )
                ],
            )
        ],
    )

    hips = JointDef(
        name="Hips",
        offset=(0, 0, 0),
        rot_kind="trunk",
        primary_child="Spine",
        is_root=True,
        children=[spine, left_leg, right_leg],
    )
    return hips


# ---------- MediaPipe → 본 끝점 매핑 -----------------------------------
# 각 본의 "world target": (parent target idx, child target idx) — child idx 는 MediaPipe 인덱스
# 합성 조인트(mid_hip 등)는 별도 테이블에서 계산.

def _compute_world_targets(mp_world: np.ndarray) -> Dict[str, np.ndarray]:
    """MediaPipe (33, 3) world landmarks → Mixamo 조인트 이름별 world 위치(cm).

    MediaPipe pose_world_landmarks: 단위는 미터, 원점은 힙 중앙 부근.
    좌표 컨벤션은 "smaller z = closer to camera" — 즉 카메라에 가까운 점일수록 z 가 작다.

    BVH 좌표계로 변환 (캐릭터-왼쪽=+X, 위=+Y, **앞=+Z**):
      bvh_x = mp_x * 100   (왼쪽 +X 그대로, m → cm)
      bvh_y = -mp_y * 100  (mp 의 down +Y → bvh 의 up +Y)
      bvh_z = -mp_z * 100  (mp 의 'closer-to-camera = smaller z' → bvh 의 'in-front = larger z')

    Z 부호를 뒤집는 이유:
      AnimatedDrawings 의 retargeter 는 forward_perp_joint_vectors 로 forward 축을
      계산해 +X 로 정렬한 뒤, X 좌표가 큰 본을 화면에 더 가까이(앞에) 렌더한다
      (animated_drawing.py:_set_draw_indices). 우리 BVH 의 +Z 가 회전 후 +X 가
      되므로, "손이 몸 앞에 있을 때 z 가 커야" 깊이 정렬이 올바르다.
      MediaPipe 는 반대(앞이 작은 z)이므로 부호 반전이 필요하다.
    """
    p = mp_world.copy().astype(np.float64)
    # m → cm + Y/Z 부호 뒤집기
    p[:, 0] *= 100.0
    p[:, 1] *= -100.0
    p[:, 2] *= -100.0

    mid_hip = (p[MP_LEFT_HIP] + p[MP_RIGHT_HIP]) * 0.5
    mid_shoulder = (p[MP_LEFT_SHOULDER] + p[MP_RIGHT_SHOULDER]) * 0.5
    # spine = 힙→어깨 사이 약 40% 지점, spine2 = 약 80% 지점
    spine = mid_hip + (mid_shoulder - mid_hip) * 0.40
    spine2 = mid_hip + (mid_shoulder - mid_hip) * 0.85

    targets: Dict[str, np.ndarray] = {
        "Hips": mid_hip,
        "Spine": spine,
        "Spine2": spine2,
        "Head": mid_shoulder + (p[MP_NOSE] - mid_shoulder) * 0.5,  # 목 위치 근사
        "LeftShoulder": p[MP_LEFT_SHOULDER],
        "LeftArm": p[MP_LEFT_ELBOW],
        "LeftForeArm": p[MP_LEFT_WRIST],
        "LeftHand": p[MP_LEFT_INDEX],
        "LeftInHandIndex": p[MP_LEFT_INDEX] + (p[MP_LEFT_INDEX] - p[MP_LEFT_WRIST]) * 0.3,
        "RightShoulder": p[MP_RIGHT_SHOULDER],
        "RightArm": p[MP_RIGHT_ELBOW],
        "RightForeArm": p[MP_RIGHT_WRIST],
        "RightHand": p[MP_RIGHT_INDEX],
        "RightInHandIndex": p[MP_RIGHT_INDEX] + (p[MP_RIGHT_INDEX] - p[MP_RIGHT_WRIST]) * 0.3,
        "LeftUpLeg": p[MP_LEFT_HIP],
        "LeftLeg": p[MP_LEFT_KNEE],
        "LeftFoot": p[MP_LEFT_ANKLE],
        "LeftToeBase": p[MP_LEFT_FOOT_INDEX],
        "RightUpLeg": p[MP_RIGHT_HIP],
        "RightLeg": p[MP_RIGHT_KNEE],
        "RightFoot": p[MP_RIGHT_ANKLE],
        "RightToeBase": p[MP_RIGHT_FOOT_INDEX],
    }
    return targets


# ---------- 회전 유틸 --------------------------------------------------
def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return np.array([1.0, 0.0, 0.0])
    return v / n


def _rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """두 단위 벡터 a → b 로의 최소 회전 행렬 (3x3). Rodrigues."""
    a = _normalize(a)
    b = _normalize(b)
    cos_t = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cos_t > 1.0 - 1e-9:
        return np.eye(3)
    if cos_t < -1.0 + 1e-9:
        # 180도: a 와 수직인 임의 축으로 회전
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = _normalize(axis)
        # Rodrigues for theta = pi
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * (K @ K)
    axis = np.cross(a, b)
    sin_t = np.linalg.norm(axis)
    axis = axis / sin_t
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + sin_t * K + (1 - cos_t) * (K @ K)


def _trunk_world_rotation(targets: Dict[str, np.ndarray]) -> np.ndarray:
    """힙선/척추선으로 트렁크(Hips) world 회전 추정.

    rest pose: +X=캐릭터-왼쪽, +Y=위, +Z=앞.
    """
    side = _normalize(targets["LeftUpLeg"] - targets["RightUpLeg"])  # → world +X
    up_raw = _normalize(targets["Spine2"] - targets["Hips"])         # → world +Y
    # side 와 up 을 직교화
    forward = _normalize(np.cross(side, up_raw))                      # → world +Z
    side = _normalize(np.cross(up_raw, forward))
    up = up_raw
    R = np.column_stack([side, up, forward])  # 열 벡터가 새 좌표축
    # 수치 오차로 det≠1 일 수 있어 정규화
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _matrix_to_yxz_euler_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """3x3 회전 행렬 → (y, x, z) 오일러각(도). intrinsic YXZ.

    Apply order: R = R_y(y) @ R_x(x) @ R_z(z)
    """
    # YXZ intrinsic: R = Ry * Rx * Rz
    # R[0,1] = -sin(y)*cos(x)*sin(z) + cos(y)*... 복잡 → 직접 도출
    # R = | cy*cz + sy*sx*sz,  -cy*sz + sy*sx*cz,  sy*cx |
    #     | cx*sz,              cx*cz,             -sx    |
    #     | -sy*cz + cy*sx*sz,  sy*sz + cy*sx*cz,  cy*cx |
    # 여기서 sX=sin(X), cX=cos(X).
    sx = -R[1, 2]
    sx = float(np.clip(sx, -1.0, 1.0))
    x = np.arcsin(sx)
    cx = np.cos(x)
    if abs(cx) > 1e-6:
        y = np.arctan2(R[0, 2], R[2, 2])
        z = np.arctan2(R[1, 0], R[1, 1])
    else:
        # gimbal lock: x = ±90
        y = np.arctan2(-R[2, 0], R[0, 0])
        z = 0.0
    return float(np.degrees(y)), float(np.degrees(x)), float(np.degrees(z))


# ---------- 프레임당 회전 계산 ----------------------------------------
def _compute_frame_rotations(
    skeleton: JointDef,
    targets: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Tuple[float, float, float]], np.ndarray]:
    """한 프레임에 대해 (조인트별 local 회전(deg, yxz), 루트 위치) 반환."""
    world_rots: Dict[str, np.ndarray] = {}
    local_rots: Dict[str, np.ndarray] = {}

    trunk_R = _trunk_world_rotation(targets)

    def visit(joint: JointDef, parent_world_R: np.ndarray, parent_name: Optional[str]):
        if joint.rot_kind == "trunk":
            R_world = trunk_R
        elif joint.rot_kind == "leaf":
            R_world = parent_world_R
        else:  # swing
            primary_name = joint.primary_child
            primary = None
            for c in joint.children:
                if primary_name is None or c.name == primary_name:
                    primary = c
                    break
            if primary is None:
                R_world = parent_world_R
            else:
                rest_dir = _normalize(np.array(primary.offset, dtype=np.float64))
                if primary.name in targets and joint.name in targets:
                    world_dir = _normalize(targets[primary.name] - targets[joint.name])
                    # local frame 에서 rest_dir 가 world_dir(in joint local) 이 되도록
                    target_local_dir = parent_world_R.T @ world_dir
                    R_local = _rotation_between_vectors(rest_dir, target_local_dir)
                    R_world = parent_world_R @ R_local
                else:
                    R_world = parent_world_R

        world_rots[joint.name] = R_world
        # local = parent_world.T @ world
        local_rots[joint.name] = parent_world_R.T @ R_world

        for c in joint.children:
            visit(c, R_world, joint.name)

    visit(skeleton, np.eye(3), None)

    # 회전 행렬 → 오일러
    euler_local: Dict[str, Tuple[float, float, float]] = {}
    for name, R in local_rots.items():
        euler_local[name] = _matrix_to_yxz_euler_deg(R)

    root_pos = targets[skeleton.name].copy()
    return euler_local, root_pos


# ---------- BVH 텍스트 출력 -------------------------------------------
def _emit_hierarchy(joint: JointDef, indent: int, lines: List[str]) -> None:
    pad = "  " * indent
    if joint.is_root:
        lines.append(f"{pad}ROOT {joint.name}")
    else:
        lines.append(f"{pad}JOINT {joint.name}")
    lines.append(f"{pad}{{")
    inner = "  " * (indent + 1)
    ox, oy, oz = joint.offset
    lines.append(f"{inner}OFFSET {ox:.4f} {oy:.4f} {oz:.4f}")
    if joint.is_root:
        lines.append(
            f"{inner}CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation"
        )
    else:
        lines.append(f"{inner}CHANNELS 3 Yrotation Xrotation Zrotation")

    for c in joint.children:
        _emit_hierarchy(c, indent + 1, lines)

    if joint.end_site_offset is not None:
        ex, ey, ez = joint.end_site_offset
        lines.append(f"{inner}End Site")
        lines.append(f"{inner}{{")
        lines.append(f"{inner}  OFFSET {ex:.4f} {ey:.4f} {ez:.4f}")
        lines.append(f"{inner}}}")

    lines.append(f"{pad}}}")


def _channel_order_dfs(joint: JointDef) -> List[str]:
    """프레임당 데이터 컬럼 순서대로 (joint_name, channel_kind) 페어 생성.

    channel_kind ∈ {'pos', 'roty', 'rotx', 'rotz'}.
    """
    out: List[str] = []
    if joint.is_root:
        out.extend([f"{joint.name}:posx", f"{joint.name}:posy", f"{joint.name}:posz"])
    out.extend([f"{joint.name}:roty", f"{joint.name}:rotx", f"{joint.name}:rotz"])
    for c in joint.children:
        out.extend(_channel_order_dfs(c))
    return out


def build_bvh_string(
    pose_sequence: np.ndarray,
    fps: float,
) -> str:
    """MediaPipe BlazePose 3D 시퀀스 → Mixamo BVH 텍스트(문자열).

    파일 I/O 없이 in-memory BVH 문자열을 반환한다. 실시간 미러링 루프에서
    매 프레임 BVH를 재빌드할 때 사용.

    Parameters
    ----------
    pose_sequence : np.ndarray, shape (T, 33, 3)
        MediaPipe world landmarks (미터 단위).
    fps : float
        BVH frame_time = 1/fps.

    Returns
    -------
    str
        HIERARCHY + MOTION 블록을 포함한 완전한 BVH 문자열.
    """
    if pose_sequence.ndim != 3 or pose_sequence.shape[1] < 33 or pose_sequence.shape[2] != 3:
        raise ValueError(
            f"pose_sequence shape (T, 33, 3) 필요, 실제: {pose_sequence.shape}"
        )

    skeleton = _build_mixamo_skeleton()
    channel_columns = _channel_order_dfs(skeleton)
    n_frames = pose_sequence.shape[0]
    frame_time = 1.0 / float(fps)

    frame_lines: List[str] = []
    for f in range(n_frames):
        targets = _compute_world_targets(pose_sequence[f])
        euler_local, root_pos = _compute_frame_rotations(skeleton, targets)

        values: List[float] = []
        for col in channel_columns:
            joint_name, kind = col.split(":")
            if kind == "posx":
                values.append(root_pos[0])
            elif kind == "posy":
                values.append(root_pos[1])
            elif kind == "posz":
                values.append(root_pos[2])
            else:
                y, x, z = euler_local[joint_name]
                if kind == "roty":
                    values.append(y)
                elif kind == "rotx":
                    values.append(x)
                elif kind == "rotz":
                    values.append(z)
        frame_lines.append(" ".join(f"{v:.4f}" for v in values))

    hier_lines: List[str] = ["HIERARCHY"]
    _emit_hierarchy(skeleton, 0, hier_lines)

    motion_lines = [
        "MOTION",
        f"Frames: {n_frames}",
        f"Frame Time: {frame_time:.6f}",
    ]

    return (
        "\n".join(hier_lines) + "\n"
        + "\n".join(motion_lines) + "\n"
        + "\n".join(frame_lines) + "\n"
    )


def write_bvh(
    pose_sequence: np.ndarray,
    output_path: str,
    fps: float,
    *,
    max_fps: Optional[float] = 50.0,
) -> str:
    """MediaPipe BlazePose 3D 시퀀스 → Mixamo BVH 파일.

    Parameters
    ----------
    pose_sequence : np.ndarray, shape (T, 33, 3)
        T 프레임의 MediaPipe world landmarks (단위: 미터).
    output_path : str
        결과 BVH 경로.
    fps : float
        원본 영상 fps. BVH frame_time = 1/fps.
    max_fps : Optional[float], default 50.0
        BVH 의 최대 fps 한도. 입력 fps 가 이보다 크면 시퀀스를 균등 다운샘플
        해 한도 이내로 맞춘다.

        기본값 50 은 AnimatedDrawings GIFWriter 가 frame duration 을 최소
        20ms 로 클램프하기 때문 ([video_render_controller.py:163-167]). GIF
        출력 시 BVH 가 50fps 초과면 인코딩이 50fps 로 잘려 결과 영상이 느려
        진다. 다운샘플하면 원본 비디오와 같은 길이/속도가 유지된다.

        MP4 출력 등 cap 이 필요 없을 때는 ``None`` 또는 ``0`` 으로 비활성화.

    Returns
    -------
    str
        저장된 BVH 경로.
    """
    if pose_sequence.ndim != 3 or pose_sequence.shape[1] < 33 or pose_sequence.shape[2] != 3:
        raise ValueError(
            f"pose_sequence shape (T, 33, 3) 필요, 실제: {pose_sequence.shape}"
        )

    fps = float(fps)
    if max_fps and fps > float(max_fps):
        step = fps / float(max_fps)
        idx = np.arange(0, pose_sequence.shape[0], step).round().astype(int)
        idx = idx[idx < pose_sequence.shape[0]]
        n_in = pose_sequence.shape[0]
        pose_sequence = pose_sequence[idx]
        logger.info(
            f"fps {fps:.2f} > max_fps {max_fps:.2f} → "
            f"{pose_sequence.shape[0]}/{n_in} 프레임으로 다운샘플 "
            f"(BVH fps = {max_fps:.2f}; 원본과 동일 길이 유지)"
        )
        fps = float(max_fps)

    bvh_text = build_bvh_string(pose_sequence, fps)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(bvh_text)

    logger.info(
        f"BVH 저장 완료: {out_path} ({pose_sequence.shape[0]} frames @ {fps:.2f}fps)"
    )
    return str(out_path)
