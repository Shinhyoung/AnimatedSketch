"""여러 참가자 얼굴을 FaceIdClient에 등록. base env(insightface 설치된 곳)에서 실행.

사용:
    conda run -n base python scripts/register_faces_cli.py \\
        --db-path output/multi/xxx/face_db.pkl \\
        --pair Alice path/to/alice.jpg \\
        --pair Bob path/to/bob.jpg

각 --pair 는 정확히 두 인수(name, image_path). 이미지는 BGR 로 로드.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2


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

    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", required=True)
    ap.add_argument(
        "--pair", nargs=2, action="append", metavar=("NAME", "IMAGE"),
        required=True,
        help="이름과 이미지 경로 쌍. 여러 번 지정 가능",
    )
    ap.add_argument("--similarity-threshold", type=float, default=0.45)
    ap.add_argument("--reset-db", action="store_true",
                    help="기존 DB 파일이 있으면 삭제 후 새로 만듦")
    args = ap.parse_args()

    from pipeline.face_id_client import FaceIdClient

    db_path = Path(args.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reset_db and db_path.exists():
        db_path.unlink()
        logging.info(f"기존 DB 삭제: {db_path}")

    client = FaceIdClient(
        db_path=db_path,
        similarity_threshold=args.similarity_threshold,
    )

    n_ok = 0
    for name, img_path in args.pair:
        p = Path(img_path)
        if not p.exists():
            logging.error(f"[{name}] 이미지 미존재: {p}")
            continue
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            logging.error(f"[{name}] cv2.imread 실패: {p}")
            continue
        try:
            n_emb = client.register(name, bgr)
            print(f"[enroll] {name} ← {p.name} (임베딩 {n_emb}개)")
            n_ok += 1
        except Exception as e:
            logging.exception(f"[{name}] 등록 실패: {e}")

    print(f"\n총 {n_ok}/{len(args.pair)}명 등록 완료. DB={db_path}")
    return 0 if n_ok == len(args.pair) else 1


if __name__ == "__main__":
    sys.exit(main())
