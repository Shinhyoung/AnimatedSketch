"""Gradio 웹 데모. 기존 파이프라인을 재사용하여 브라우저에서 실행.

실행:
    conda activate animated_drawings
    python demo/app.py                     # 로컬 + 퍼블릭(gradio.live) URL
    python demo/app.py --no-share          # 로컬 LAN만 공유
    python demo/app.py --port 8000         # 포트 변경
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

# 프로젝트 루트를 sys.path에 추가
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import gradio as gr
import numpy as np

from capture.image_preprocessor import ImagePreprocessor
from pipeline.animation_runner import (
    MOTIONS_WITHOUT_RETARGET,
    run_animation_subprocess,
    start_live_mirror,
    start_multi_mirror,
)
from pipeline.annotation_fixer import AnnotationFixerServer, find_latest_char_dir
from pipeline.annotation_runner import run_annotation
from pipeline.torchserve_client import TorchServeClient
from pipeline.video_motion_extractor import (
    extract_bvh_subprocess,
    generate_custom_motion_cfg,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("demo")

# ---- 싱글턴 리소스 ------------------------------------------------
CLIENT = TorchServeClient()
PREPROCESSOR = ImagePreprocessor()
OUTPUT_ROOT = ROOT / "output" / "web"
SAMPLE_IMG = ROOT / "AnimatedDrawings" / "examples" / "drawings" / "garlic.png"
# 활성 fix_annotations 서버 (없으면 None)
FIXER: Optional[AnnotationFixerServer] = None
# 가장 최근에 만든 세션 디렉터리 (재렌더에 사용)
LAST_SESSION_DIR: Optional[Path] = None
# 활성 실시간 미러링 프로세스 (render_proc, sender_proc). 없으면 None.
LIVE_MIRROR_PROCS: Optional[tuple] = None
# 활성 다인 세션 프로세스 (renderer_proc, vision_proc). 없으면 None.
MULTI_MIRROR_PROCS: Optional[tuple] = None
# 다인 세션 최대 참가자 수 (Gradio 반복 행 개수)
MULTI_MAX_PARTICIPANTS = 5


def discover_motions() -> list[str]:
    motion_dir = ROOT / "AnimatedDrawings" / "examples" / "config" / "motion"
    if not motion_dir.exists():
        return ["dab"]
    names = [p.stem for p in motion_dir.glob("*.yaml")
             if p.stem not in MOTIONS_WITHOUT_RETARGET]
    return sorted(names) or ["dab"]


def torchserve_status() -> str:
    return "✅ Healthy" if CLIENT.is_healthy() else "❌ 미응답"


def animate(image: Optional[np.ndarray], motion: str,
            motion_source: str, custom_video: Optional[str],
            output_format: str = "gif",
            progress: gr.Progress = gr.Progress()) -> tuple[str, str]:
    """이미지 → 전처리 → 주석 → 렌더 파이프라인.

    motion_source = "preset"  → 프리셋 모션(motion 인자) 사용
    motion_source = "video"   → custom_video 에서 BVH 추출 후 사용
    output_format = "gif" | "mp4"
        gif 는 GIFWriter 가 50fps 로 클램프하므로 BVH 도 자동 50fps 다운샘플.
        mp4 는 정확한 fps 보존 가능 → BVH cap 비활성.
    """
    if image is None:
        raise gr.Error("이미지를 업로드하거나 웹캠으로 촬영하세요.")
    if motion_source == "video" and not custom_video:
        raise gr.Error("비디오 모드에서는 .mp4 파일을 업로드하세요.")
    fmt = (output_format or "gif").lower()
    if fmt not in ("gif", "mp4"):
        fmt = "gif"

    progress(0.03, desc="TorchServe 상태 확인 중…")
    if not CLIENT.is_healthy():
        raise gr.Error(
            "TorchServe가 응답하지 않습니다. 서버 관리자에게 문의하거나 "
            "start_torchserve 스크립트를 먼저 실행하세요."
        )

    global LAST_SESSION_DIR
    session = time.strftime("%Y%m%d_%H%M%S_") + str(int(time.time() * 1000) % 1000)
    session_dir = OUTPUT_ROOT / session
    session_dir.mkdir(parents=True, exist_ok=True)
    LAST_SESSION_DIR = session_dir
    raw_path = session_dir / "raw.png"

    progress(0.08, desc="이미지 저장 중…")
    # Gradio는 RGB numpy 배열을 전달 → OpenCV(BGR)로 변환하여 저장
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(raw_path), bgr)

    progress(0.15, desc="전처리 (원근 보정 + 정사각 크롭)…")
    processed = session_dir / "preprocessed.png"
    try:
        PREPROCESSOR.process_file(str(raw_path), str(processed))
    except Exception as e:
        raise gr.Error(f"전처리 실패: {e}")

    progress(0.25, desc="캐릭터 검출 + 포즈 추정 (TorchServe)…")
    annot_dir = session_dir / "char"
    if not run_annotation(str(processed), str(annot_dir)):
        raise gr.Error(
            "주석 생성 실패. 흰 배경에 팔다리가 분명한 단일 사람 캐릭터 "
            "그림인지 확인해주세요."
        )

    custom_motion_cfg: Optional[str] = None
    if motion_source == "video":
        progress(0.45, desc="비디오에서 모션 추출 중 (MediaPipe BlazePose 3D)…")
        bvh_path = session_dir / "custom_motion.bvh"
        # gif 출력이면 50fps cap, mp4 면 cap 비활성 (정확한 sync)
        max_fps_cap = None if fmt == "mp4" else 50.0
        try:
            extract_bvh_subprocess(
                video_path=custom_video,
                output_bvh_path=str(bvh_path),
                model_complexity=2,
                max_fps=max_fps_cap,
            )
            custom_motion_cfg = str(session_dir / "custom_motion.yaml")
            generate_custom_motion_cfg(str(bvh_path), custom_motion_cfg)
        except Exception as e:
            raise gr.Error(
                f"비디오에서 모션을 추출하지 못했습니다: {e}\n"
                "인물이 명확히 보이는 영상인지 확인해주세요."
            )

    if motion_source == "video":
        render_desc = f"애니메이션 렌더 중 (custom video → {fmt})…"
    else:
        render_desc = f"애니메이션 렌더 중 ({motion} → {fmt})…"
    progress(0.78, desc=render_desc)
    out_path = session_dir / f"animation.{fmt}"
    ok = run_animation_subprocess(
        char_annotation_dir=str(annot_dir),
        output_path=str(out_path),
        motion=motion,
        output_format=fmt,
        custom_motion_cfg=custom_motion_cfg,
    )
    if not ok or not out_path.exists():
        raise gr.Error(
            "애니메이션 렌더 실패. 선택한 모션과 캐릭터 스켈레톤이 호환되지 "
            "않을 수 있습니다."
        )

    progress(1.0, desc="완료!")
    logger.info(f"세션 {session} 완료: {out_path}")
    path = str(out_path)
    # outputs 순서: (gif_preview, mp4_preview, download)
    if fmt == "mp4":
        return None, path, path
    return path, None, path


# ---- 주석 수정(fix_annotations) 도구 헬퍼 -----------------------
def _resolve_char_dir(manual_path: str) -> Path:
    """수동 입력 경로 → 최근 세션 → 에러 순으로 char 폴더를 찾는다."""
    if manual_path and manual_path.strip():
        p = Path(manual_path.strip())
        # char_cfg.yaml 이 있는 폴더거나, 부모에 char/ 하위가 있는 경우 모두 허용
        if (p / "char_cfg.yaml").exists():
            return p
        if (p / "char" / "char_cfg.yaml").exists():
            return p / "char"
        raise gr.Error(f"입력한 경로에 char_cfg.yaml 이 없습니다: {p}")
    # 자동: 최근 세션
    if LAST_SESSION_DIR is not None:
        candidate = LAST_SESSION_DIR / "char"
        if (candidate / "char_cfg.yaml").exists():
            return candidate
    latest = find_latest_char_dir(str(OUTPUT_ROOT))
    if latest is None:
        # demo/web 폴더에 없으면 메인 output 폴더에서도 찾아봄
        latest = find_latest_char_dir(str(ROOT / "output"))
    if latest is None:
        raise gr.Error(
            "최근 char 폴더를 찾을 수 없습니다. 먼저 애니메이션을 한 번 생성하거나 "
            "char 폴더 경로를 직접 입력하세요."
        )
    return latest


def fixer_start(manual_char_path: str) -> str:
    global FIXER
    char_dir = _resolve_char_dir(manual_char_path)
    if FIXER is not None and FIXER.is_running():
        return (
            f"이미 실행 중: [{FIXER.url}]({FIXER.url}) — 대상 char: `{FIXER.char_dir}`"
        )
    FIXER = AnnotationFixerServer(str(char_dir), port=5050)
    try:
        if not FIXER.start(wait_ready=True, timeout=15):
            FIXER = None
            raise gr.Error("주석 수정 서버 기동 시간 초과")
    except FileNotFoundError as e:
        FIXER = None
        raise gr.Error(str(e))
    except Exception as e:
        FIXER = None
        raise gr.Error(f"주석 수정 서버 기동 실패: {e}")
    return (
        f"✅ 주석 수정 도구 실행 중: [{FIXER.url}]({FIXER.url})\n\n"
        f"- 대상 char 폴더: `{FIXER.char_dir}`\n"
        "- 브라우저에서 위 URL을 열어 스켈레톤/마스크를 수정 후 저장(submit)하세요.\n"
        "- 수정 후 아래 **'수정된 주석으로 다시 렌더'** 버튼을 누르면 새 GIF가 생성됩니다."
    )


def fixer_stop() -> str:
    global FIXER
    if FIXER is None:
        return "수정 도구가 실행 중이 아닙니다."
    try:
        FIXER.stop()
    finally:
        FIXER = None
    return "🛑 주석 수정 도구 정지됨."


# ---- 실시간 미러링 헬퍼 ----------------------------------------
def _annotate_image_for_live(image: np.ndarray, progress: gr.Progress) -> Path:
    """새 세션을 만들어 이미지 → 전처리 → 주석 생성 → char 폴더를 반환.

    animate()의 첫 몇 단계와 동일하지만 애니메이션 렌더는 건너뛴다 — 실시간
    미러링은 char_cfg.yaml + texture.png + mask.png 만 있으면 되므로.
    """
    global LAST_SESSION_DIR
    if not CLIENT.is_healthy():
        raise gr.Error(
            "TorchServe가 응답하지 않습니다. 서버 관리자에게 문의하거나 "
            "start_torchserve 스크립트를 먼저 실행하세요."
        )

    session = time.strftime("%Y%m%d_%H%M%S_") + str(int(time.time() * 1000) % 1000)
    session_dir = OUTPUT_ROOT / session
    session_dir.mkdir(parents=True, exist_ok=True)
    LAST_SESSION_DIR = session_dir
    raw_path = session_dir / "raw.png"

    progress(0.1, desc="이미지 저장 중…")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(raw_path), bgr)

    progress(0.3, desc="전처리 (원근 보정 + 정사각 크롭)…")
    processed = session_dir / "preprocessed.png"
    try:
        PREPROCESSOR.process_file(str(raw_path), str(processed))
    except Exception as e:
        raise gr.Error(f"전처리 실패: {e}")

    progress(0.6, desc="캐릭터 검출 + 포즈 추정 (TorchServe)…")
    annot_dir = session_dir / "char"
    if not run_annotation(str(processed), str(annot_dir)):
        raise gr.Error(
            "주석 생성 실패. 흰 배경에 팔다리가 분명한 단일 사람 캐릭터 "
            "그림인지 확인해주세요."
        )
    progress(0.95, desc="실시간 미러링 시작…")
    return annot_dir


def live_mirror_start(image: Optional[np.ndarray], manual_char_path: str,
                      camera_source: str, camera_index: int,
                      show_preview: bool, draw_rig: bool,
                      progress: gr.Progress = gr.Progress()) -> str:
    """RealSense/웹캠 + MediaPipe 로부터 실시간 포즈를 받아 캐릭터를 별도 GLFW 창에서 구동.

    ``image`` 가 주어지면 자동으로 새 세션을 만들어 전처리·주석 생성을 수행한 뒤
    그 char 폴더로 미러링을 시작한다. 이미지 없으면 ``manual_char_path`` 또는 최근
    세션을 사용하는 기존 동작.
    """
    global LIVE_MIRROR_PROCS
    if LIVE_MIRROR_PROCS is not None:
        rp, sp = LIVE_MIRROR_PROCS
        if rp.poll() is None:
            return "이미 실행 중입니다. 먼저 정지하세요."
        # 좀비 정리
        LIVE_MIRROR_PROCS = None

    if image is not None:
        char_dir = _annotate_image_for_live(image, progress)
    else:
        char_dir = _resolve_char_dir(manual_char_path)
    try:
        procs = start_live_mirror(
            char_annotation_dir=str(char_dir),
            osc_host="127.0.0.1",
            osc_port=9000,
            start_sender=True,
            camera_source=camera_source,
            camera_index=int(camera_index),
            show_preview=bool(show_preview),
            draw_rig=bool(draw_rig),
        )
    except Exception as e:
        raise gr.Error(f"실시간 미러링 시작 실패: {e}")

    LIVE_MIRROR_PROCS = procs
    preview_msg = (
        "- 디버그 미리보기 창(스켈레톤 오버레이)이 함께 열립니다.\n"
        if show_preview else ""
    )
    source_note = (
        "(방금 업로드한 이미지에서 자동 생성됨)" if image is not None else ""
    )
    return (
        f"✅ 실시간 미러링 실행 중 (별도 GLFW 창).\n\n"
        f"- 대상 char 폴더: `{char_dir}` {source_note}\n"
        f"- 카메라 소스: `{camera_source}`, index=`{camera_index}`\n"
        f"- OSC 경로: `127.0.0.1:9000`\n"
        f"{preview_msg}\n"
        "카메라 앞에서 움직이면 캐릭터가 실시간으로 따라합니다. "
        "GLFW 창에서 `Q` 또는 `ESC` 를 누르거나 이 아래 정지 버튼을 누르면 종료됩니다."
    )


def live_mirror_stop() -> str:
    global LIVE_MIRROR_PROCS
    if LIVE_MIRROR_PROCS is None:
        return "실시간 미러링이 실행 중이 아닙니다."
    render_proc, sender_proc = LIVE_MIRROR_PROCS
    for name, p in (("sender", sender_proc), ("render", render_proc)):
        if p is None:
            continue
        try:
            p.terminate()
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        except Exception as e:
            logger.warning(f"{name} 종료 실패: {e}")
    LIVE_MIRROR_PROCS = None
    return "🛑 실시간 미러링 정지됨."


# ---- 다인 세션 헬퍼 ----------------------------------------------
def _save_face_image(session_dir: Path, name: str, face_img: np.ndarray) -> Path:
    """참가자 얼굴 사진을 세션 폴더에 BGR로 저장, 경로 반환."""
    person_dir = session_dir / name.strip().lower().replace(" ", "_")
    person_dir.mkdir(parents=True, exist_ok=True)
    face_path = person_dir / "face.png"
    bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(face_path), bgr)
    return face_path


def _enroll_faces_subprocess(
    vision_env: str, db_path: Path, name_image_pairs: list, similarity_threshold: float
) -> None:
    """base env(insightface 설치)에서 register_faces_cli.py 를 subprocess로 실행.

    Gradio는 animated_drawings env(Py 3.8)에서 도는데 insightface가 없어
    직접 등록 불가. 얼굴 인식은 vision env에서 처리.
    """
    import subprocess
    project_root = ROOT
    script = project_root / "scripts" / "register_faces_cli.py"
    if not script.exists():
        raise RuntimeError(f"register_faces_cli.py 없음: {script}")
    cmd = [
        "conda", "run", "-n", vision_env, "--no-capture-output",
        "python", str(script),
        "--db-path", str(db_path),
        "--similarity-threshold", str(similarity_threshold),
        "--reset-db",
    ]
    for name, img_path in name_image_pairs:
        cmd.extend(["--pair", name, str(img_path)])
    logger.info(f"얼굴 등록 subprocess: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-1500:]
        raise RuntimeError(
            f"얼굴 등록 실패 (exit={proc.returncode}). vision env `{vision_env}` "
            f"에 insightface + onnxruntime-gpu 가 설치되어 있는지 확인.\n{tail}"
        )
    logger.info(f"얼굴 등록 완료:\n{(proc.stdout or '')[-500:]}")


def _create_char_for_participant(session_dir: Path, name: str, drawing_img: np.ndarray) -> Path:
    """단일 참가자 손그림 → 전처리 → TorchServe 주석 생성. char 폴더 반환."""
    person_dir = session_dir / name.strip().lower().replace(" ", "_")
    person_dir.mkdir(parents=True, exist_ok=True)
    raw_path = person_dir / "raw.png"
    bgr = cv2.cvtColor(drawing_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(raw_path), bgr)
    processed = person_dir / "preprocessed.png"
    PREPROCESSOR.process_file(str(raw_path), str(processed))
    annot_dir = person_dir / "char"
    if not run_annotation(str(processed), str(annot_dir)):
        raise RuntimeError(f"[{name}] 주석 생성 실패")
    return annot_dir


def multi_session_start(
    vision_env: str, camera_source: str, camera_index: int, draw_rig: bool,
    show_preview: bool, pose_backend: str,
    reverify_interval: float, similarity_threshold: float,
    *slots,  # 각 참가자 3개 컴포넌트가 flatten되어 옴: name1, face1, drawing1, name2, ...
    progress: gr.Progress = gr.Progress(),
) -> str:
    """N명 등록 → FaceDB + char 폴더 → session_config → 자식 프로세스 기동."""
    global MULTI_MIRROR_PROCS
    if MULTI_MIRROR_PROCS is not None:
        rp, vp = MULTI_MIRROR_PROCS
        if rp.poll() is None or (vp is not None and vp.poll() is None):
            return "이미 실행 중입니다. 먼저 정지하세요."
        MULTI_MIRROR_PROCS = None

    if not CLIENT.is_healthy():
        raise gr.Error("TorchServe 미응답. start_torchserve 먼저 실행.")

    # slots을 (name, face, drawing) 튜플 리스트로 재구성
    participants_raw: list = []
    for i in range(0, len(slots), 3):
        name_val = (slots[i] or "").strip()
        face_val = slots[i + 1]
        draw_val = slots[i + 2]
        if not name_val or face_val is None or draw_val is None:
            continue
        participants_raw.append((name_val, face_val, draw_val))
    if len(participants_raw) < 2:
        raise gr.Error("최소 2명의 이름·얼굴사진·손그림을 모두 채워야 합니다.")

    # 새 세션 디렉터리
    session_ts = time.strftime("%Y%m%d_%H%M%S")
    session_dir = ROOT / "output" / "multi" / session_ts
    session_dir.mkdir(parents=True, exist_ok=True)

    # face DB 초기화 (매 세션 새 DB) — 실제 등록은 아래 subprocess에서
    face_db_path = session_dir / "face_db.pkl"
    if face_db_path.exists():
        face_db_path.unlink()

    # 1단계: 참가자마다 얼굴 사진을 저장하고 캐릭터 폴더 생성 (in-process)
    participants: list = []
    face_pairs: list = []  # (name, image_path) — 얼굴 등록 subprocess에 전달
    for idx, (name, face_img, draw_img) in enumerate(participants_raw):
        progress(0.1 + 0.5 * (idx / len(participants_raw)),
                 desc=f"[{name}] 손그림 주석 생성…")
        try:
            face_path = _save_face_image(session_dir, name, face_img)
            face_pairs.append((name, face_path))
        except Exception as e:
            raise gr.Error(f"[{name}] 얼굴 사진 저장 실패: {e}")
        try:
            char_dir = _create_char_for_participant(session_dir, name, draw_img)
        except Exception as e:
            raise gr.Error(f"[{name}] 캐릭터 생성 실패: {e}")
        participants.append({
            "name": name,
            "char_dir": str(char_dir),
            "face_image": str(face_path),
        })

    # 2단계: vision env(insightface 있는 곳)에서 얼굴 등록 subprocess 실행
    progress(0.7, desc="FaceDB 등록 (vision env)…")
    try:
        _enroll_faces_subprocess(
            vision_env or "base", face_db_path, face_pairs, similarity_threshold
        )
    except Exception as e:
        raise gr.Error(str(e))

    # session_config.json 저장
    progress(0.9, desc="세션 시작…")
    session_cfg = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "osc_host": "127.0.0.1",
        "osc_port": 9000,
        "face_db_path": str(face_db_path),
        "participants": participants,
    }
    session_cfg_path = session_dir / "session_config.json"
    session_cfg_path.write_text(
        json.dumps(session_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 자식 프로세스 기동
    try:
        procs = start_multi_mirror(
            session_config_path=str(session_cfg_path),
            vision_env=vision_env or "base",
            start_sender=True,
            camera_source=camera_source,
            camera_index=int(camera_index),
            reverify_interval=float(reverify_interval),
            similarity_threshold=float(similarity_threshold),
            draw_rig=bool(draw_rig),
            show_preview=bool(show_preview),
            pose_backend=str(pose_backend or "yolo"),
        )
    except Exception as e:
        raise gr.Error(f"다인 미러링 시작 실패: {e}")
    MULTI_MIRROR_PROCS = procs

    return (
        f"✅ 다인 세션 실행 중 ({len(participants)}명, 별도 GLFW 창).\n\n"
        f"- 세션 디렉터리: `{session_dir}`\n"
        f"- 등록 명단: {', '.join(p['name'] for p in participants)}\n"
        f"- FaceDB: `{face_db_path.name}` (vision env=`{vision_env}` 에서 등록)\n"
        f"- OSC: 127.0.0.1:9000, "
        f"재검증: {reverify_interval:.1f}s, similarity_threshold: {similarity_threshold}\n\n"
        "카메라 앞에 등록된 사람들이 서면 각자의 캐릭터가 자기를 따라 합니다. "
        "GLFW 창의 `Q`/`ESC` 또는 아래 정지 버튼으로 종료."
    )


def multi_session_stop() -> str:
    global MULTI_MIRROR_PROCS
    if MULTI_MIRROR_PROCS is None:
        return "다인 세션이 실행 중이 아닙니다."
    renderer_proc, vision_proc = MULTI_MIRROR_PROCS
    for label, p in (("vision", vision_proc), ("renderer", renderer_proc)):
        if p is None:
            continue
        try:
            p.terminate()
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        except Exception as e:
            logger.warning(f"{label} 종료 실패: {e}")
    MULTI_MIRROR_PROCS = None
    return "🛑 다인 세션 정지됨."


def fixer_rerender(motion: str, output_format: str = "gif") -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """LAST_SESSION_DIR 또는 활성 FIXER 의 char 폴더로 같은 세션을 다시 렌더."""
    if FIXER is not None:
        char_dir = FIXER.char_dir
    elif LAST_SESSION_DIR is not None and (LAST_SESSION_DIR / "char" / "char_cfg.yaml").exists():
        char_dir = LAST_SESSION_DIR / "char"
    else:
        latest = find_latest_char_dir(str(OUTPUT_ROOT)) or find_latest_char_dir(str(ROOT / "output"))
        if latest is None:
            raise gr.Error("재렌더 대상 char 폴더가 없습니다.")
        char_dir = latest

    fmt = (output_format or "gif").lower()
    if fmt not in ("gif", "mp4"):
        fmt = "gif"
    session_dir = char_dir.parent
    custom_motion_cfg = session_dir / "custom_motion.yaml"
    custom_motion_cfg_str = (
        str(custom_motion_cfg) if custom_motion_cfg.exists() else None
    )
    out_path = session_dir / f"animation.{fmt}"
    ok = run_animation_subprocess(
        char_annotation_dir=str(char_dir),
        output_path=str(out_path),
        motion=motion or "dab",
        output_format=fmt,
        custom_motion_cfg=custom_motion_cfg_str,
    )
    if not ok or not out_path.exists():
        raise gr.Error("재렌더 실패")
    msg = f"✅ 재렌더 완료: `{out_path}` " + (
        "(custom 비디오 모션 유지)" if custom_motion_cfg_str else "(프리셋 모션)"
    )
    path = str(out_path)
    # outputs 순서: (gif_preview, mp4_preview, download, fixer_status)
    if fmt == "mp4":
        return None, path, path, msg
    return path, None, path, msg


def build_ui() -> gr.Blocks:
    motions = discover_motions()
    default_motion = "dab" if "dab" in motions else motions[0]

    with gr.Blocks(
        title="RealSense × AnimatedDrawings Web Demo",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
            # 🎨 AnimatedDrawings Web Demo

            손그림 이미지를 업로드하거나 웹캠으로 촬영하면 **캐릭터 검출 → 포즈 추정
            → BVH 리타겟** 파이프라인을 거쳐 애니메이션으로 변환합니다.

            - **입력 팁**: 흰 배경 위에 팔다리가 분명하게 그려진 **단일 사람 캐릭터**.
            - **모션**: `dab` / `jumping` / `wave_hello` / `zombie` (fair1 스켈레톤),
              `jumping_jacks` (cmu1 스켈레톤).
            - 처리에는 약 15~20초가 소요됩니다.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="손그림 이미지",
                    type="numpy",
                    source="upload",
                    height=360,
                )
                source_input = gr.Radio(
                    choices=[
                        ("프리셋 모션", "preset"),
                        ("비디오(.mp4)에서 추출", "video"),
                    ],
                    value="preset",
                    label="모션 소스",
                )
                motion_input = gr.Dropdown(
                    choices=motions,
                    value=default_motion,
                    label="프리셋 모션",
                    visible=True,
                )
                video_input = gr.Video(
                    label="모션 비디오 (.mp4 / .mov / .webm 등)",
                    visible=False,
                )
                video_hint = gr.Markdown(
                    "📹 **MediaPipe BlazePose 3D**로 비디오에서 33개 3D 키포인트를 "
                    "추출 후 Mixamo 본 이름의 BVH 로 변환하여 캐릭터에 리타겟합니다. "
                    "처리 시간은 대략 영상 길이의 0.5~2배가 소요됩니다.",
                    visible=False,
                )
                output_format_input = gr.Radio(
                    choices=[
                        ("GIF (50fps 한도 — 60fps 영상은 자동 다운샘플)", "gif"),
                        ("MP4 (원본 fps 보존, 권장)", "mp4"),
                    ],
                    value="gif",
                    label="출력 포맷",
                )
                with gr.Row():
                    run_btn = gr.Button("애니메이션 생성", variant="primary")
                    clear_btn = gr.Button("초기화")

                if SAMPLE_IMG.exists():
                    gr.Examples(
                        examples=[[str(SAMPLE_IMG), m] for m in motions],
                        inputs=[image_input, motion_input],
                        label="예제 (프리셋 모션)",
                    )

                ts_label = gr.Markdown(f"**TorchServe 상태**: {torchserve_status()}")
                refresh_btn = gr.Button("상태 새로고침", size="sm")

            with gr.Column(scale=1):
                result_gif = gr.Image(
                    label="생성된 애니메이션 (GIF 미리보기)",
                    type="filepath",
                    height=480,
                    visible=True,
                )
                result_mp4 = gr.Video(
                    label="생성된 애니메이션 (MP4)",
                    height=480,
                    visible=False,
                )
                gr.Markdown(
                    "💡 GIF 모드에서 **다운로드는 아래 파일 영역**에서 받으세요. "
                    "미리보기의 다운로드 아이콘은 PNG 한 프레임만 저장합니다."
                )
                download = gr.File(
                    label="📥 애니메이션 다운로드",
                    file_count="single",
                    type="file",
                )

        def _toggle_source(src: str):
            is_preset = src == "preset"
            return (
                gr.update(visible=is_preset),       # motion_input
                gr.update(visible=not is_preset),   # video_input
                gr.update(visible=not is_preset),   # video_hint
            )

        source_input.change(
            fn=_toggle_source,
            inputs=[source_input],
            outputs=[motion_input, video_input, video_hint],
        )

        run_btn.click(
            fn=animate,
            inputs=[image_input, motion_input, source_input, video_input,
                    output_format_input],
            outputs=[result_gif, result_mp4, download],
        )

        def _toggle_output_widget(fmt: str):
            is_gif = fmt == "gif"
            return gr.update(visible=is_gif), gr.update(visible=not is_gif)

        output_format_input.change(
            fn=_toggle_output_widget,
            inputs=[output_format_input],
            outputs=[result_gif, result_mp4],
        )

        clear_btn.click(
            fn=lambda: (None, None, None, None, None),
            inputs=[],
            outputs=[image_input, video_input, result_gif, result_mp4, download],
        )

        refresh_btn.click(
            fn=lambda: f"**TorchServe 상태**: {torchserve_status()}",
            inputs=[],
            outputs=[ts_label],
        )

        # ---- 주석 수정 도구 (선택) -------------------------------------
        with gr.Accordion("🔧 주석 수정 도구 (스켈레톤·마스크 보정)", open=False):
            gr.Markdown(
                """
                AnimatedDrawings 공식 **fix_annotations** Flask 앱을 띄워
                `char_cfg.yaml` 의 관절 위치와 마스크 윤곽을 브라우저에서 수동
                보정합니다. 보정 후 **다시 렌더** 버튼으로 같은 세션을 재렌더합니다.

                - 자동 모드: 가장 최근에 생성한 char 폴더를 사용 (입력란 비우기)
                - 수동 모드: char 폴더 또는 그 부모 세션 폴더 경로 지정
                - 비디오 모드로 만든 세션은 `custom_motion.yaml` 을 자동 재사용
                """
            )
            fixer_char_input = gr.Textbox(
                label="char 폴더 경로 (선택)", value="",
                placeholder="비워두면 가장 최근 세션을 사용",
            )
            with gr.Row():
                fixer_start_btn = gr.Button("수정 도구 열기", variant="primary")
                fixer_stop_btn = gr.Button("수정 도구 정지")
            fixer_status = gr.Markdown("도구 미실행")
            with gr.Row():
                rerender_motion = gr.Dropdown(
                    choices=motions, value=default_motion,
                    label="(프리셋 모션 세션일 때) 사용할 모션",
                    scale=2,
                )
                rerender_format = gr.Radio(
                    choices=[("GIF", "gif"), ("MP4", "mp4")],
                    value="gif",
                    label="출력 포맷",
                    scale=1,
                )
                rerender_btn = gr.Button("✅ 수정된 주석으로 다시 렌더", variant="primary", scale=1)
            rerender_result_gif = gr.Image(
                label="재렌더 결과 (GIF)", type="filepath", height=360, visible=True,
            )
            rerender_result_mp4 = gr.Video(
                label="재렌더 결과 (MP4)", height=360, visible=False,
            )
            rerender_download = gr.File(
                label="📥 재렌더 결과 다운로드", file_count="single", type="file",
            )

            fixer_start_btn.click(
                fn=fixer_start,
                inputs=[fixer_char_input],
                outputs=[fixer_status],
            )
            fixer_stop_btn.click(
                fn=fixer_stop, inputs=[], outputs=[fixer_status],
            )
            rerender_format.change(
                fn=_toggle_output_widget,
                inputs=[rerender_format],
                outputs=[rerender_result_gif, rerender_result_mp4],
            )
            rerender_btn.click(
                fn=fixer_rerender,
                inputs=[rerender_motion, rerender_format],
                outputs=[rerender_result_gif, rerender_result_mp4,
                         rerender_download, fixer_status],
            )

        # ---- 실시간 미러링 -----------------------------------------------
        with gr.Accordion("🎥 실시간 미러링 (카메라 → 캐릭터)", open=False):
            gr.Markdown(
                """
                RealSense D455 또는 일반 웹캠 앞에서 움직이면 캐릭터가 실시간으로
                따라합니다. MediaPipe BlazePose 로 33 keypoint를 추출해 OSC 로
                로컬 렌더 프로세스에 전달합니다. 캐릭터 렌더는 **별도 GLFW 창**에서
                뜨며(브라우저 안에서 재생 아님) 1인 트래킹 전용입니다.

                캐릭터 소스는 아래 셋 중 하나로 결정됩니다 (우선순위 상단→하단):
                1. **이미지 업로드** — 새 세션을 자동 생성해 주석까지 처리 후 미러링
                2. **char 폴더 경로** — 이미 만든 char 폴더 지정
                3. **자동** — 가장 최근에 생성한 char 폴더 사용
                """
            )
            live_image_input = gr.Image(
                label="이미지 업로드 (선택) — 있으면 자동으로 주석 생성 후 미러링",
                type="numpy",
                sources=["upload", "webcam"],
                height=240,
            )
            live_char_input = gr.Textbox(
                label="char 폴더 경로 (선택, 이미지 없을 때만 사용)", value="",
                placeholder="비워두면 가장 최근 세션을 사용",
            )
            with gr.Row():
                live_source = gr.Radio(
                    choices=[("RealSense D455", "realsense"), ("웹캠", "webcam")],
                    value="realsense",
                    label="카메라 소스",
                    scale=2,
                )
                live_cam_idx = gr.Number(
                    label="웹캠 인덱스 (webcam일 때)", value=0, precision=0, scale=1,
                )
            live_preview = gr.Checkbox(
                label="🐛 디버그: 카메라 미리보기 창 표시 (스켈레톤 오버레이)",
                value=False,
            )
            live_draw_rig = gr.Checkbox(
                label="🦴 디버그: 캐릭터 뼈대(rig) 오버레이 표시 (GLFW 창)",
                value=False,
            )
            with gr.Row():
                live_start_btn = gr.Button("▶ 실시간 미러링 시작", variant="primary")
                live_stop_btn = gr.Button("⏹ 정지")
            live_status = gr.Markdown("미러링 미실행")

            live_start_btn.click(
                fn=live_mirror_start,
                inputs=[live_image_input, live_char_input, live_source,
                        live_cam_idx, live_preview, live_draw_rig],
                outputs=[live_status],
            )
            live_stop_btn.click(
                fn=live_mirror_stop, inputs=[], outputs=[live_status],
            )

        # ---- 다인 세션 (FaceID + 4~5인 미러링) ---------------------------
        with gr.Accordion("🎭 다인 세션 (FaceID 매칭 · 4~5명)", open=False):
            gr.Markdown(
                f"""
                각 참가자마다 **이름 + 얼굴 사진 + 손그림**을 입력한 뒤 세션 시작을 누르면:

                1. 얼굴을 FaceDatabase(SCRFD + AdaFace)에 등록
                2. 손그림 → 전처리 + TorchServe 주석 → char 폴더 생성
                3. session_config.json 저장 후 vision 서비스(YOLO+FaceID)와 렌더러(N인 GLFW) 자식 프로세스 자동 기동

                카메라 앞에 각자 서면 얼굴 인식으로 자기 캐릭터가 자기만 따라 합니다.

                - **최대 참가자**: {MULTI_MAX_PARTICIPANTS}명 (남은 슬롯은 비워 두면 스킵)
                - **얼굴 인식**: 새 track_id 등장 시 1회 + 재검증 주기마다 갱신
                - **vision env**: FaceID/insightface + ultralytics가 있는 conda env 이름 (기본 `base`)
                """
            )
            with gr.Row():
                multi_vision_env = gr.Textbox(
                    label="vision conda env", value="base", scale=2,
                )
                multi_source = gr.Radio(
                    choices=[("RealSense D455", "realsense"), ("웹캠", "webcam")],
                    value="realsense", label="카메라 소스", scale=2,
                )
                multi_cam_idx = gr.Number(
                    label="웹캠 인덱스", value=0, precision=0, scale=1,
                )
            with gr.Row():
                multi_reverify = gr.Slider(
                    minimum=1.0, maximum=15.0, value=5.0, step=0.5,
                    label="얼굴 재검증 주기 (초)", scale=2,
                )
                multi_threshold = gr.Slider(
                    minimum=0.2, maximum=0.7, value=0.45, step=0.01,
                    label="유사도 임계값", scale=2,
                )
                multi_draw_rig = gr.Checkbox(
                    label="🦴 rig 오버레이", value=False, scale=1,
                )
                multi_preview = gr.Checkbox(
                    label="🐛 카메라 프리뷰(스켈레톤+이름)", value=True, scale=1,
                )
                multi_pose_backend = gr.Radio(
                    choices=[("YOLO-pose", "yolo"), ("RTMPose ONNX", "rtmpose")],
                    value="rtmpose",
                    label="Pose backend",
                    scale=2,
                )

            # 참가자 슬롯: 이름 + 얼굴 + 손그림 (repeatable up to N)
            multi_slot_inputs: list = []
            for i in range(MULTI_MAX_PARTICIPANTS):
                with gr.Row():
                    p_name = gr.Textbox(
                        label=f"참가자 {i+1} 이름", placeholder="선택 사항",
                        scale=1,
                    )
                    p_face = gr.Image(
                        label=f"참가자 {i+1} 얼굴 사진",
                        type="numpy", sources=["upload", "webcam"], height=200,
                        scale=2,
                    )
                    p_drawing = gr.Image(
                        label=f"참가자 {i+1} 손그림",
                        type="numpy", sources=["upload", "webcam"], height=200,
                        scale=2,
                    )
                multi_slot_inputs.extend([p_name, p_face, p_drawing])

            with gr.Row():
                multi_start_btn = gr.Button("▶ 다인 세션 시작", variant="primary")
                multi_stop_btn = gr.Button("⏹ 세션 정지")
            multi_status = gr.Markdown("다인 세션 미실행")

            multi_start_btn.click(
                fn=multi_session_start,
                inputs=[multi_vision_env, multi_source, multi_cam_idx,
                        multi_draw_rig, multi_preview, multi_pose_backend,
                        multi_reverify, multi_threshold,
                        *multi_slot_inputs],
                outputs=[multi_status],
            )
            multi_stop_btn.click(
                fn=multi_session_stop, inputs=[], outputs=[multi_status],
            )

    return demo


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0",
                    help="바인딩 호스트 (LAN 공유를 위해 기본 0.0.0.0)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-share", action="store_true",
                    help="gradio.live 퍼블릭 URL 생성 안 함")
    return ap.parse_args()


def _cleanup_live_mirror_on_exit() -> None:
    global LIVE_MIRROR_PROCS
    if LIVE_MIRROR_PROCS is None:
        return
    render_proc, sender_proc = LIVE_MIRROR_PROCS
    for p in (sender_proc, render_proc):
        if p is None:
            continue
        try:
            p.terminate()
            try:
                p.wait(timeout=2)
            except Exception:
                p.kill()
        except Exception:
            pass
    LIVE_MIRROR_PROCS = None


def _cleanup_multi_mirror_on_exit() -> None:
    global MULTI_MIRROR_PROCS
    if MULTI_MIRROR_PROCS is None:
        return
    renderer_proc, vision_proc = MULTI_MIRROR_PROCS
    for p in (vision_proc, renderer_proc):
        if p is None:
            continue
        try:
            p.terminate()
            try:
                p.wait(timeout=2)
            except Exception:
                p.kill()
        except Exception:
            pass
    MULTI_MIRROR_PROCS = None


def _cleanup_fixer_on_exit() -> None:
    global FIXER
    if FIXER is not None:
        try:
            FIXER.stop()
        except Exception:
            pass
        FIXER = None


def main() -> None:
    import atexit
    atexit.register(_cleanup_fixer_on_exit)
    atexit.register(_cleanup_live_mirror_on_exit)
    atexit.register(_cleanup_multi_mirror_on_exit)
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not CLIENT.is_healthy():
        logger.warning(
            "TorchServe가 응답하지 않습니다. start_torchserve 스크립트를 "
            "먼저 실행하거나 서버를 확인하세요. (데모 UI는 그대로 뜨지만 "
            "생성 버튼은 오류를 반환합니다.)"
        )

    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=not args.no_share,
        inbrowser=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
