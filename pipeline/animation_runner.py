"""
MVC YAML config를 동적으로 생성하고 AnimatedDrawings의 render.start()를 호출.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Optional  # noqa: F401  (used in type hints below)

import yaml

logger = logging.getLogger(__name__)


def _add_animated_drawings_to_path() -> None:
    here = Path(__file__).resolve().parent.parent
    ad_root = here / "AnimatedDrawings"
    if ad_root.exists() and str(ad_root) not in sys.path:
        sys.path.insert(0, str(ad_root))


def _find_motion_cfg(motion_name: str) -> Optional[Path]:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "AnimatedDrawings" / "examples" / "config" / "motion" / f"{motion_name}.yaml",
        here / "AnimatedDrawings" / "examples" / "config" / "motion" / motion_name / "config.yaml",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _find_retarget_cfg(name: str) -> Optional[Path]:
    here = Path(__file__).resolve().parent.parent
    candidates = [
        here / "AnimatedDrawings" / "examples" / "config" / "retarget" / f"{name}.yaml",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def run_animation(char_annotation_dir: str,
                  output_path: str,
                  motion: str = "dab",
                  retarget: str | None = None,
                  output_format: str = "gif",
                  custom_motion_cfg: str | None = None) -> bool:
    """
    render 구성 파일을 임시로 만들고 AnimatedDrawings.render.start()를 호출.

    custom_motion_cfg가 주어지면 motion 인자는 무시되고 해당 YAML이 그대로 사용된다.

    retarget이 None이면 자동 결정:
      - custom_motion_cfg 가 있으면 ``CUSTOM_VIDEO_RETARGET`` (mixamo_fff)
      - 없으면 ``resolve_retarget(motion)``

    이렇게 두면 비디오 BVH (mixamo 본 이름) 가 fair1_ppf 같은 비호환 retarget 으로
    잘못 매칭되는 일을 막을 수 있다 (RightHandEnd 누락 등 본 이름 불일치 에러).
    """
    _add_animated_drawings_to_path()

    char_dir = Path(char_annotation_dir).resolve()
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    char_cfg = char_dir / "char_cfg.yaml"
    if not char_cfg.exists():
        logger.error(f"char_cfg.yaml을 찾을 수 없음: {char_cfg}")
        return False

    if custom_motion_cfg:
        motion_cfg: Optional[Path] = Path(custom_motion_cfg)
        if not motion_cfg.exists():
            logger.error(f"custom motion config 없음: {motion_cfg}")
            return False
        effective_retarget = retarget or CUSTOM_VIDEO_RETARGET
    else:
        motion_cfg = _find_motion_cfg(motion)
        effective_retarget = retarget or resolve_retarget(motion)
    retarget_cfg = _find_retarget_cfg(effective_retarget)
    if motion_cfg is None or retarget_cfg is None:
        logger.error(
            f"motion/retarget 설정을 찾을 수 없음: motion={motion}, "
            f"retarget={effective_retarget}"
        )
        return False

    mvc = {
        "scene": {
            "ANIMATED_CHARACTERS": [{
                "character_cfg": str(char_cfg),
                "motion_cfg": str(motion_cfg),
                "retarget_cfg": str(retarget_cfg),
            }],
        },
        "controller": {
            "MODE": "video_render",
            "OUTPUT_VIDEO_PATH": str(out_path),
        },
        "view": {
            "USE_MESH_TEXTURE": True,
        },
    }

    mvc_path = char_dir / "mvc_cfg.yaml"
    with open(mvc_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(mvc, f, allow_unicode=True)

    try:
        from animated_drawings import render  # type: ignore
    except Exception as e:
        logger.error(f"animated_drawings 모듈 import 실패: {e}")
        return False

    try:
        render.start(str(mvc_path))
        logger.info(f"애니메이션 렌더 완료: {out_path}")
        return True
    except Exception as e:
        logger.exception(f"애니메이션 렌더 실패: {e}")
        return False


# 모션 → 호환 리타겟 매핑. BVH 스켈레톤이 다르면 retargeter에서 KeyError 발생.
MOTION_RETARGET_MAP: dict[str, str] = {
    "dab": "fair1_ppf",
    "jumping": "fair1_ppf",
    "wave_hello": "fair1_ppf",
    "zombie": "fair1_ppf",
    "jumping_jacks": "cmu1_pfp",
    # jesse_dance는 rokoko 스켈레톤(LeftShoulder/LeftArm 등 Mixamo 호환 본 이름)을 쓰므로
    # mixamo_fff 리타겟과 호환된다 (공식 rokoko_motion_example.yaml 참조).
    "jesse_dance": "mixamo_fff",
    # Mixamo 원본 BVH (본 이름에 `mixamorig:` 프리픽스 + LeftHandIndex1 사용).
    "gangnam_style": "mixamorig_fff",
    "salsa_dancing": "mixamorig_fff",
}

# 리타겟이 매핑되지 않은 모션 (현재 모든 6개 모션이 매핑됨).
MOTIONS_WITHOUT_RETARGET: set[str] = set()

# 비디오 추출 BVH(bvh_writer가 생성)는 Mixamo 본 이름이라 mixamo_fff 와 호환.
CUSTOM_VIDEO_RETARGET = "mixamo_fff"


def resolve_retarget(motion: str, fallback: str = "fair1_ppf") -> str:
    """모션 이름으로부터 호환 리타겟 이름을 결정."""
    return MOTION_RETARGET_MAP.get(motion, fallback)


def start_multi_mirror(session_config_path: str,
                       *,
                       vision_env: str = "base",
                       start_sender: bool = True,
                       camera_source: str = "realsense",
                       camera_index: int = 0,
                       reverify_interval: float = 5.0,
                       similarity_threshold: float = 0.45,
                       draw_rig: bool = False,
                       show_preview: bool = False,
                       pose_backend: str = "yolo") -> tuple:
    """다인 실시간 미러링 시작. vision(다인 pose+FaceID) + renderer(N인 GLFW) 자식 프로세스 관리.

    vision 은 별도 conda env(``vision_env``)에서 실행 — FaceID/ultralytics 가 있는 env.
    renderer 는 현재 Gradio 프로세스와 같은 env(animated_drawings).

    Returns:
        (renderer_proc, vision_proc_or_None)
    """
    import json
    project_root = Path(__file__).resolve().parent.parent
    session_cfg_path = Path(session_config_path).resolve()
    if not session_cfg_path.exists():
        raise FileNotFoundError(f"session config 없음: {session_cfg_path}")

    session = json.loads(session_cfg_path.read_text(encoding="utf-8"))
    osc_host = str(session.get("osc_host", "127.0.0.1"))
    osc_port = int(session.get("osc_port", 9000))
    face_db_path = session.get("face_db_path")
    if not face_db_path:
        raise ValueError("session_config.json에 face_db_path 필드 필요")

    render_script = project_root / "scripts" / "multi_mirror_cli.py"
    if not render_script.exists():
        raise FileNotFoundError(f"multi_mirror_cli.py 없음: {render_script}")
    render_cmd = [
        sys.executable, str(render_script),
        "--session-config", str(session_cfg_path),
    ]
    if draw_rig:
        render_cmd.append("--draw-rig")
    logger.info(f"multi_stream render 기동: {' '.join(render_cmd)}")
    renderer_proc = subprocess.Popen(render_cmd, cwd=str(project_root))

    vision_proc = None
    if start_sender:
        vision_cmd = [
            "conda", "run", "-n", vision_env, "--no-capture-output",
            "python", "-m", "pipeline.multi_pose_sender",
            "--source", camera_source,
            "--camera-index", str(camera_index),
            "--face-db", str(Path(face_db_path).resolve()),
            "--osc-host", osc_host,
            "--osc-port", str(osc_port),
            "--reverify-interval", str(reverify_interval),
            "--similarity-threshold", str(similarity_threshold),
        ]
        if show_preview:
            vision_cmd.append("--preview")
        if pose_backend and pose_backend != "yolo":
            vision_cmd.extend(["--pose-backend", pose_backend])
        logger.info(f"multi_pose_sender 기동 (env={vision_env}): {' '.join(vision_cmd)}")
        vision_proc = subprocess.Popen(vision_cmd, cwd=str(project_root))

    return renderer_proc, vision_proc


def start_live_mirror(char_annotation_dir: str,
                      osc_host: str = "127.0.0.1",
                      osc_port: int = 9000,
                      start_sender: bool = True,
                      camera_source: str = "realsense",
                      camera_index: int = 0,
                      show_preview: bool = False,
                      draw_rig: bool = False) -> tuple:
    """실시간 미러링 시작. 두 개의 자식 프로세스를 띄우고 Popen 객체를 반환.

    반환값: (render_proc, sender_proc_or_None)
    호출자가 두 프로세스를 관리하고 종료할 책임을 진다.

    Notes
    -----
    - render 프로세스는 GLFW 창을 메인 스레드로 띄우기 위해 subprocess 로 분리.
    - sender 프로세스는 MediaPipe/RealSense 로딩이 무거워 렌더와 격리.
    """
    project_root = Path(__file__).resolve().parent.parent
    render_script = project_root / "scripts" / "live_mirror_cli.py"
    if not render_script.exists():
        raise FileNotFoundError(f"live_mirror_cli.py 없음: {render_script}")

    render_cmd = [
        sys.executable, str(render_script),
        "--char-dir", str(char_annotation_dir),
        "--osc-host", osc_host,
        "--osc-port", str(osc_port),
    ]
    if draw_rig:
        render_cmd.append("--draw-rig")
    logger.info(f"live_stream render 기동: {' '.join(render_cmd)}")
    render_proc = subprocess.Popen(render_cmd, cwd=str(project_root))

    sender_proc = None
    if start_sender:
        sender_cmd = [
            sys.executable, "-m", "pipeline.live_pose_sender",
            "--host", osc_host,
            "--port", str(osc_port),
            "--source", camera_source,
            "--camera-index", str(camera_index),
        ]
        if show_preview:
            sender_cmd.append("--preview")
        logger.info(f"live_pose_sender 기동: {' '.join(sender_cmd)}")
        sender_proc = subprocess.Popen(sender_cmd, cwd=str(project_root))

    return render_proc, sender_proc


def run_animation_subprocess(char_annotation_dir: str,
                             output_path: str,
                             motion: str = "dab",
                             retarget: str | None = None,
                             output_format: str = "gif",
                             timeout: int = 300,
                             custom_motion_cfg: str | None = None) -> bool:
    """
    render.start()를 자식 프로세스에서 실행.

    AnimatedDrawings의 render.start()는 내부적으로 glfw로 OpenGL 창을 생성하는데,
    Windows에서 GLFW는 메인 스레드 외부(tkinter worker thread)에서 호출하면 실패한다.
    자식 프로세스의 메인 스레드에서 깨끗하게 실행하기 위해 subprocess로 분리한다.
    """
    project_root = Path(__file__).resolve().parent.parent
    script = project_root / "scripts" / "render_animation_cli.py"
    if not script.exists():
        logger.error(f"렌더 CLI 스크립트 없음: {script}")
        return False

    if custom_motion_cfg:
        # 커스텀 motion config의 BVH 스켈레톤은 mixamo (bvh_writer 가 보장).
        effective_retarget = retarget or CUSTOM_VIDEO_RETARGET
    else:
        effective_retarget = retarget or resolve_retarget(motion)

    # 서브프로세스 결과의 '파일 존재 여부'로 성공 판정하기 위해 기존 산출물 제거
    out_p = Path(output_path)
    if out_p.exists():
        try:
            out_p.unlink()
        except Exception as e:
            logger.warning(f"기존 출력 파일 제거 실패: {e}")

    cmd = [
        sys.executable, str(script),
        "--char-dir", str(char_annotation_dir),
        "--output", str(output_path),
        "--motion", motion,
        "--retarget", effective_retarget,
        "--format", output_format,
    ]
    if custom_motion_cfg:
        cmd.extend(["--custom-motion-cfg", str(custom_motion_cfg)])
    logger.info(f"렌더 서브프로세스 기동: {' '.join(cmd)}")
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
        if result.stdout:
            logger.info(f"[render stdout tail]\n...{result.stdout[-2000:]}")
        if result.stderr:
            logger.info(f"[render stderr tail]\n...{result.stderr[-2000:]}")
        output_exists = Path(output_path).exists()
        if result.returncode != 0:
            logger.error(
                f"렌더 서브프로세스 실패 exit={result.returncode}, "
                f"file_exists={output_exists}"
            )
            # Windows GLFW가 종료 시 비정상 exit code를 남기더라도
            # 파일이 성공적으로 생성되었으면 성공으로 간주
            return output_exists
        return output_exists
    except subprocess.TimeoutExpired as e:
        logger.error(f"렌더 서브프로세스 타임아웃 (stderr={getattr(e, 'stderr', None)})")
        return Path(output_path).exists()
    except Exception as e:
        logger.exception(f"렌더 서브프로세스 예외: {e}")
        return Path(output_path).exists()
