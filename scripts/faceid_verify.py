"""M1 검증 스크립트: vendored/faceid + FaceIdClient 왕복 등록·식별.

사용:
    conda activate faceid_vision
    python scripts/faceid_verify.py \\
        --enroll "Alice" --enroll-image path/to/alice.jpg \\
        --identify path/to/query.jpg

또는 sample 모드 (faceid_single의 registered_faces/ 에서 자동 선택):
    python scripts/faceid_verify.py --sample-dir C:/0.shinhyoung/Project/5.FaceID/faceid_single/registered_faces
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2


def _setup_paths() -> None:
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


def _load_bgr(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지 로드 실패: {path}")
    return img


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _setup_paths()

    ap = argparse.ArgumentParser()
    ap.add_argument("--db-path", default="output/multi/_verify_face_db.pkl")
    ap.add_argument("--enroll", help="등록 이름")
    ap.add_argument("--enroll-image", help="등록 이미지 경로")
    ap.add_argument("--identify", help="식별할 이미지 경로")
    ap.add_argument(
        "--sample-dir",
        help="자동 모드: 이 디렉터리의 각 하위 폴더 이름을 사람 이름으로, 첫 이미지를 등록용으로 사용",
    )
    ap.add_argument("--use-cpu", action="store_true", help="GPU 대신 CPU 강제")
    args = ap.parse_args()

    from pipeline.face_id_client import FaceIdClient

    db_path = Path(args.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()  # 매 실행 clean start

    client = FaceIdClient(db_path=db_path, use_gpu=not args.use_cpu)

    if args.sample_dir:
        sample_root = Path(args.sample_dir)
        if not sample_root.exists():
            print(f"sample-dir 없음: {sample_root}")
            return 1
        person_dirs = [p for p in sample_root.iterdir() if p.is_dir()]
        if not person_dirs:
            print(f"sample-dir에 하위 폴더가 없습니다: {sample_root}")
            return 1

        enrolled = []
        for pdir in person_dirs[:5]:
            imgs = sorted(list(pdir.glob("*.jpg")) + list(pdir.glob("*.png")))
            if not imgs:
                continue
            first = imgs[0]
            try:
                n = client.register(pdir.name, _load_bgr(first))
                print(f"[enroll] {pdir.name} <- {first.name}  (임베딩 {n}개)")
                enrolled.append((pdir.name, imgs))
            except Exception as e:
                print(f"[enroll] {pdir.name} 실패: {e}")

        print(f"\n등록 완료: {client.list_registered()}\n")

        # 각 인물의 다른 사진을 이용해 식별 검증
        print("=== 식별 검증 (등록에 쓰지 않은 사진으로) ===")
        for name, imgs in enrolled:
            if len(imgs) < 2:
                print(f"[skip] {name}: 검증용 사진 부족")
                continue
            query = imgs[1]
            pred_name, score = client.identify(_load_bgr(query))
            mark = "✅" if pred_name == name else "❌"
            print(f"{mark} truth={name}  query={query.name}  →  pred={pred_name} (score={score:.3f})")

        return 0

    # 수동 모드
    if args.enroll and args.enroll_image:
        n = client.register(args.enroll, _load_bgr(Path(args.enroll_image)))
        print(f"[enroll] {args.enroll} (임베딩 {n}개)")

    if args.identify:
        pred, score = client.identify(_load_bgr(Path(args.identify)))
        print(f"[identify] {args.identify} → {pred} (score={score:.3f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
