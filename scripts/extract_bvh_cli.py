"""자식 프로세스로 비디오 → BVH 추출 실행.

MediaPipe 가 부모 GUI/Gradio 프로세스의 메모리/스레드 상태와 간섭하지 않도록
독립 프로세스에서 호출된다. 기존 render_animation_cli.py 와 동일한 패턴.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _setup_paths() -> None:
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    _setup_paths()
    from pipeline.bvh_writer import write_bvh
    from pipeline.pose_3d_extractor import extract_pose_sequence

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-complexity", type=int, default=2,
                    help="MediaPipe Pose model_complexity (0~2). 2가 가장 정확하나 느림")
    ap.add_argument("--max-fps", type=float, default=50.0,
                    help="BVH 의 최대 fps 한도 (기본 50, GIF 호환). 0 이면 비활성")
    args = ap.parse_args()

    try:
        seq, fps = extract_pose_sequence(
            args.video,
            model_complexity=args.model_complexity,
        )
    except Exception as e:
        logging.exception(f"포즈 추출 실패: {e}")
        return 2

    max_fps = args.max_fps if args.max_fps and args.max_fps > 0 else None
    try:
        write_bvh(seq, args.output, fps, max_fps=max_fps)
    except Exception as e:
        logging.exception(f"BVH 작성 실패: {e}")
        return 3

    return 0


if __name__ == "__main__":
    sys.exit(main())
