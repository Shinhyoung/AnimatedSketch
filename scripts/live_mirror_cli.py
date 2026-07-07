"""실시간 미러링 진입점.

MVC config를 임시로 만들어 AnimatedDrawings의 live_stream 컨트롤러로 실행.
OSC 포트에서 33 landmarks를 수신하여 캐릭터를 실시간 구동한다.

사용 예:
    python scripts/live_mirror_cli.py --char-dir output/web/20260611_xxx/char --osc-port 9000
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml


def _setup_paths() -> None:
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    ad_root = here / "AnimatedDrawings"
    if str(ad_root) not in sys.path:
        sys.path.insert(0, str(ad_root))


def _resolve_seed_source() -> Path:
    """Retargeter 초기화용 시드 BVH.

    build_bvh_string이 만든 스켈레톤(=live-update로 덮어쓸 스켈레톤)과 정확히
    동일해야 하므로, 프로젝트 내 recorded custom_motion.bvh 중 하나를 사용한다.
    없으면 rokoko jesse_dance로 폴백(스켈레톤 일치성은 build_bvh_string 정의와
    맞춰야 하므로 검증됨).
    """
    project_root = Path(__file__).resolve().parent.parent
    recorded = sorted((project_root / "output").glob("*/custom_motion.bvh"), reverse=True)
    if recorded:
        return recorded[0]
    fallback = project_root / "AnimatedDrawings" / "examples" / "bvh" / "rokoko" / "jesse_dance.bvh"
    if fallback.exists():
        return fallback
    raise FileNotFoundError("seed용 BVH를 찾을 수 없음")


def _write_seed_bvh(path: Path) -> None:
    """실제 recorded BVH의 1프레임을 시드로 사용. Retargeter init 시 skeleton_fwd
    계산이 대칭 T-pose에서 NaN을 내는 것을 회피한다. 이후 매 프레임 재빌드로 교체됨.
    """
    src = _resolve_seed_source()
    lines = src.read_text(encoding="utf-8").splitlines()

    # Split HIERARCHY / MOTION and take first motion frame only
    motion_idx = None
    for i, l in enumerate(lines):
        if l.strip() == "MOTION":
            motion_idx = i
            break
    if motion_idx is None:
        raise ValueError(f"seed BVH에 MOTION 섹션 없음: {src}")

    header = lines[:motion_idx + 1]
    # find Frames / Frame Time lines
    frames_line_idx = motion_idx + 1
    frame_time_line_idx = motion_idx + 2
    first_frame_line_idx = motion_idx + 3

    out = header + [
        "Frames: 1",
        lines[frame_time_line_idx],
        lines[first_frame_line_idx],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _write_motion_cfg(bvh_path: Path, cfg_path: Path) -> None:
    """live_stream용 임시 motion config.

    bvh_writer 가 이미 +Y=up, +X=character-left, +Z=viewer 방향의 좌표계로 출력하므로
    up 은 "+y" (video BVH 파이프라인 generate_custom_motion_cfg 와 동일).
    scale 은 동일 파이프라인의 0.005 를 재사용.
    """
    motion = {
        "filepath": str(bvh_path),
        "start_frame_idx": 0,
        "end_frame_idx": 1,
        "groundplane_joint": "LeftFoot",
        "forward_perp_joint_vectors": [
            ["LeftShoulder", "RightShoulder"],
            ["LeftUpLeg", "RightUpLeg"],
        ],
        "scale": 0.005,
        "up": "+y",
    }
    cfg_path.write_text(yaml.safe_dump(motion, allow_unicode=True), encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    _setup_paths()

    ap = argparse.ArgumentParser()
    ap.add_argument("--char-dir", required=True, help="char_cfg.yaml이 있는 디렉터리")
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=9000)
    ap.add_argument("--retarget", default="mixamo_fff",
                    help="build_bvh_string가 만드는 Mixamo 본 이름과 호환되는 retarget")
    ap.add_argument("--draw-rig", action="store_true",
                    help="캐릭터 스켈레톤(뼈대)을 GLFW 창에 오버레이 표시")
    args = ap.parse_args()

    char_dir = Path(args.char_dir).resolve()
    char_cfg = char_dir / "char_cfg.yaml"
    if not char_cfg.exists():
        logging.error(f"char_cfg.yaml 없음: {char_cfg}")
        return 1

    project_root = Path(__file__).resolve().parent.parent
    retarget_cfg = project_root / "AnimatedDrawings" / "examples" / "config" / "retarget" / f"{args.retarget}.yaml"
    if not retarget_cfg.exists():
        logging.error(f"retarget cfg 없음: {retarget_cfg}")
        return 1

    with tempfile.TemporaryDirectory(prefix="live_mirror_") as td:
        td_path = Path(td)
        bvh_path = td_path / "seed.bvh"
        motion_cfg_path = td_path / "motion.yaml"
        _write_seed_bvh(bvh_path)
        _write_motion_cfg(bvh_path, motion_cfg_path)

        mvc = {
            "scene": {
                "ANIMATED_CHARACTERS": [{
                    "character_cfg": str(char_cfg),
                    "motion_cfg": str(motion_cfg_path),
                    "retarget_cfg": str(retarget_cfg),
                }],
            },
            "controller": {
                "MODE": "live_stream",
                "OSC_HOST": args.osc_host,
                "OSC_PORT": args.osc_port,
            },
            "view": {
                "USE_MESH_TEXTURE": True,
                "DRAW_AD_RIG": bool(args.draw_rig),
            },
        }
        mvc_path = td_path / "mvc.yaml"
        mvc_path.write_text(yaml.safe_dump(mvc, allow_unicode=True), encoding="utf-8")

        from animated_drawings import render  # noqa: WPS433
        logging.info(f"live_stream 시작: OSC {args.osc_host}:{args.osc_port}")
        render.start(str(mvc_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
