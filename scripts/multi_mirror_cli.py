"""다인 실시간 미러링 renderer 진입점.

session_config.json을 로드해 각 참가자의 char_dir로 씬을 구성하고,
AnimatedDrawings의 multi_stream MODE로 GLFW 창 하나에 N명 렌더.

session_config.json 스키마:
    {
        "created_at": "...",
        "osc_port": 9000,
        "participants": [
            {"name": "Alice", "char_dir": "output/multi/xxx/alice/char"},
            {"name": "Bob",   "char_dir": "output/multi/xxx/bob/char"}
        ]
    }
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml


def _setup_paths() -> None:
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    ad_root = here / "AnimatedDrawings"
    if str(ad_root) not in sys.path:
        sys.path.insert(0, str(ad_root))


def _resolve_seed_source(project_root: Path) -> Path:
    """Retargeter 초기화용 시드 BVH — 실제 녹화 BVH 1프레임 슬라이스."""
    recorded = sorted((project_root / "output").glob("*/custom_motion.bvh"), reverse=True)
    if recorded:
        return recorded[0]
    fallback = project_root / "AnimatedDrawings" / "examples" / "bvh" / "rokoko" / "jesse_dance.bvh"
    if fallback.exists():
        return fallback
    raise FileNotFoundError("seed용 BVH를 찾을 수 없음")


def _write_seed_bvh(path: Path, project_root: Path) -> None:
    src = _resolve_seed_source(project_root)
    lines = src.read_text(encoding="utf-8").splitlines()
    motion_idx = None
    for i, l in enumerate(lines):
        if l.strip() == "MOTION":
            motion_idx = i
            break
    if motion_idx is None:
        raise ValueError(f"seed BVH에 MOTION 없음: {src}")
    header = lines[:motion_idx + 1]
    out = header + [
        "Frames: 1",
        lines[motion_idx + 2],
        lines[motion_idx + 3],
    ]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _write_motion_cfg(bvh_path: Path, cfg_path: Path) -> None:
    """live 시나리오와 동일. bvh_writer가 +Y=up을 만들므로 up: +y."""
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
    ap.add_argument("--session-config", required=True,
                    help="session_config.json 경로")
    ap.add_argument("--retarget", default="mixamo_fff")
    ap.add_argument("--draw-rig", action="store_true")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    session_cfg_path = Path(args.session_config)
    if not session_cfg_path.exists():
        logging.error(f"session config 없음: {session_cfg_path}")
        return 1

    session = json.loads(session_cfg_path.read_text(encoding="utf-8"))
    osc_port = int(session.get("osc_port", 9000))
    osc_host = str(session.get("osc_host", "127.0.0.1"))
    participants = session.get("participants") or []
    if not participants:
        logging.error("session에 participants가 비어 있음")
        return 1

    retarget_cfg = (
        project_root / "AnimatedDrawings" / "examples" / "config" / "retarget"
        / f"{args.retarget}.yaml"
    )
    if not retarget_cfg.exists():
        logging.error(f"retarget cfg 없음: {retarget_cfg}")
        return 1

    # 참가자 검증 + char_cfg.yaml 존재 확인
    checked: List[dict] = []
    for p in participants:
        name = p.get("name")
        char_dir = p.get("char_dir")
        if not name or not char_dir:
            logging.warning(f"불완전한 참가자 항목 스킵: {p}")
            continue
        char_cfg = Path(char_dir) / "char_cfg.yaml"
        if not char_cfg.exists():
            logging.warning(f"[{name}] char_cfg.yaml 미존재: {char_cfg} → 스킵")
            continue
        checked.append({"name": name, "char_dir": Path(char_dir).resolve(),
                        "char_cfg": char_cfg.resolve()})
    if not checked:
        logging.error("유효한 참가자가 없습니다.")
        return 1
    logging.info(
        f"multi_stream 시작: OSC={osc_host}:{osc_port}, participants="
        f"{[p['name'] for p in checked]}"
    )

    # 임시 seed BVH + motion cfg 를 캐릭터 수만큼 만들지 않아도 됨 —
    # 모든 캐릭터가 같은 motion_cfg 를 참조해도 무방 (retargeter는 char별로 독립).
    with tempfile.TemporaryDirectory(prefix="multi_mirror_") as td:
        td_path = Path(td)
        bvh_path = td_path / "seed.bvh"
        motion_cfg_path = td_path / "motion.yaml"
        _write_seed_bvh(bvh_path, project_root)
        _write_motion_cfg(bvh_path, motion_cfg_path)

        animated_characters = []
        for p in checked:
            animated_characters.append({
                "character_cfg": str(p["char_cfg"]),
                "motion_cfg": str(motion_cfg_path),
                "retarget_cfg": str(retarget_cfg),
            })
        mvc = {
            "scene": {"ANIMATED_CHARACTERS": animated_characters},
            "controller": {
                "MODE": "multi_stream",
                "OSC_HOST": osc_host,
                "OSC_PORT": osc_port,
                "PARTICIPANT_NAMES": [p["name"] for p in checked],
            },
            "view": {
                "USE_MESH_TEXTURE": True,
                "DRAW_AD_RIG": bool(args.draw_rig),
                # 다인 씬에서 창을 넉넉히 잡음
                "WINDOW_DIMENSIONS": [1280, 720],
            },
        }
        mvc_path = td_path / "mvc.yaml"
        mvc_path.write_text(yaml.safe_dump(mvc, allow_unicode=True), encoding="utf-8")

        from animated_drawings import render  # noqa: WPS433
        render.start(str(mvc_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
