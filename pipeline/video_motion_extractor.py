"""비디오(.mp4) → BVH 오케스트레이터.

전체 흐름:
    .mp4
      → MediaPipe BlazePose 3D (pose_3d_extractor)
      → Mixamo 본 이름 BVH 변환 (bvh_writer)
      → motion config YAML 동적 생성
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

import yaml

logger = logging.getLogger(__name__)


def generate_custom_motion_cfg(
    bvh_path: str,
    motion_cfg_path: str,
) -> str:
    """custom BVH에 대한 AnimatedDrawings motion config YAML 생성.

    mixamo_fff retarget 호환 본 이름을 가진 BVH를 가정한다 (bvh_writer가 보장).
    값들은 jesse_dance.yaml(rokoko 스켈레톤)과 동일한 의미를 따른다.
    """
    cfg = {
        "filepath": str(Path(bvh_path).resolve()),
        "start_frame_idx": 0,
        "end_frame_idx": None,
        "groundplane_joint": "LeftFoot",
        "forward_perp_joint_vectors": [
            ["LeftShoulder", "RightShoulder"],
            ["LeftUpLeg", "RightUpLeg"],
        ],
        "scale": 0.005,
        "up": "+y",
    }
    out = Path(motion_cfg_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    logger.info(f"custom motion config 생성: {out}")
    return str(out)


def _default_max_fps_for(output_format: Optional[str]) -> Optional[float]:
    """출력 포맷별 BVH fps 한도.

    - gif: 50fps (AnimatedDrawings GIFWriter 가 frame duration 최소 20ms 로 클램프)
    - mp4 / None: 제한 없음 (MP4Writer 는 round(1/delta_t) 로 정확한 fps 유지)
    """
    if output_format and output_format.lower() == "mp4":
        return None
    # 기본값 (gif 포함, 알 수 없는 포맷도 보수적으로 cap)
    return 50.0


def extract_bvh_from_video(
    video_path: str,
    output_bvh_path: str,
    *,
    model_complexity: int = 2,
    max_fps: Optional[float] = 50.0,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> str:
    """동일 프로세스에서 비디오 → BVH 변환.

    같은 프로세스에서 호출하면 mediapipe import가 부모 프로세스를 무겁게 만들 수
    있으므로 GUI/데모에서는 :func:`extract_bvh_subprocess` 를 사용하길 권장.

    Parameters
    ----------
    max_fps : Optional[float], default 50.0
        BVH 의 최대 fps 한도. GIF 출력 호환성을 위해 기본 50.
        MP4 출력 등 cap 이 필요 없을 때는 ``None`` 또는 ``0``.
    """
    from pipeline.bvh_writer import write_bvh
    from pipeline.pose_3d_extractor import extract_pose_sequence

    if progress_callback:
        progress_callback("비디오 분석 시작", 0.05)

    def _pose_progress(cur: int, total: int) -> None:
        if progress_callback and total > 0:
            progress_callback(f"포즈 추출 {cur}/{total}", 0.05 + 0.85 * (cur / max(total, 1)))

    seq, fps = extract_pose_sequence(
        video_path,
        model_complexity=model_complexity,
        progress_callback=_pose_progress,
    )

    if progress_callback:
        progress_callback("BVH 변환 중", 0.92)

    out = write_bvh(seq, output_bvh_path, fps, max_fps=max_fps)

    if progress_callback:
        progress_callback("완료", 1.0)
    return out


def extract_bvh_subprocess(
    video_path: str,
    output_bvh_path: str,
    *,
    model_complexity: int = 2,
    max_fps: Optional[float] = 50.0,
    timeout: Optional[int] = None,
) -> str:
    """비디오 → BVH 추출을 자식 프로세스로 실행.

    MediaPipe 가 부모 프로세스의 GIL/CUDA 컨텍스트와 충돌하는 것을 회피한다.
    렌더 파이프라인이 동일한 패턴을 쓰는 것과 일관성도 맞춘다.

    Returns
    -------
    str
        생성된 BVH 경로.
    """
    project_root = Path(__file__).resolve().parent.parent
    script = project_root / "scripts" / "extract_bvh_cli.py"
    if not script.exists():
        raise FileNotFoundError(f"CLI 스크립트 없음: {script}")

    cmd = [
        sys.executable,
        str(script),
        "--video", str(video_path),
        "--output", str(output_bvh_path),
        "--model-complexity", str(int(model_complexity)),
    ]
    if max_fps is not None:
        cmd.extend(["--max-fps", str(float(max_fps))])
    else:
        cmd.extend(["--max-fps", "0"])  # 0 = 비활성
    logger.info(f"BVH 추출 서브프로세스 기동: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("BVH 추출 시간 초과")

    if result.stdout:
        logger.info(f"[extract stdout tail]\n...{result.stdout[-1500:]}")
    if result.stderr:
        logger.info(f"[extract stderr tail]\n...{result.stderr[-1500:]}")

    out = Path(output_bvh_path)
    if result.returncode != 0 and not out.exists():
        raise RuntimeError(
            f"BVH 추출 서브프로세스 실패 (exit={result.returncode}). "
            f"stderr: {(result.stderr or '')[-500:]}"
        )
    if not out.exists():
        raise RuntimeError("BVH 파일이 생성되지 않았습니다.")
    return str(out)
