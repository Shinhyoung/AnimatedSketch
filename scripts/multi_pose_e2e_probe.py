"""M3+M4 end-to-end 검증: 로컬에서 receiver + sender를 동시 구동해 OSC 왕복 확인.

메인 스레드에서:
    - MultiPoseReceiver 를 daemon 스레드로 열고
    - VisionService 를 인라인 루프로 몇 초간 돌린 뒤
    - 수신된 pose/face/roster 스냅샷을 요약 출력.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np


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
    ap.add_argument("--face-db", default="output/multi/_verify_face_db.pkl")
    ap.add_argument("--osc-port", type=int, default=9911)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--source", choices=["realsense", "webcam"], default="realsense")
    args = ap.parse_args()

    from pipeline.multi_pose_receiver import MultiPoseReceiver
    from pipeline.multi_pose_sender import (
        VisionService, _open_realsense, _open_webcam,
    )

    face_db = Path(args.face_db)
    if not face_db.exists():
        print(f"face DB 미존재: {face_db}. faceid_verify 로 먼저 등록하세요.")
        return 1

    rx = MultiPoseReceiver(port=args.osc_port)
    rx.start()

    svc = VisionService(
        yolo_model="yolo11n-pose.pt",
        yolo_tracker="botsort.yaml",
        yolo_conf=0.3,
        face_db_path=face_db,
        similarity_threshold=0.45,
        reverify_interval=3.0,  # 짧게 잡아서 검증 로직도 트리거
        osc_host="127.0.0.1",
        osc_port=args.osc_port,
    )

    rs_pipeline = None
    cap = None
    if args.source == "realsense":
        try:
            rs_pipeline = _open_realsense(640, 480, 30)
        except Exception as e:
            print(f"RealSense 실패 ({e}), 웹캠 폴백")
            cap = _open_webcam(0, 640, 480, 30)
    else:
        cap = _open_webcam(0, 640, 480, 30)

    def _read():
        if rs_pipeline is not None:
            frames = rs_pipeline.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                return None
            return np.asanyarray(color.get_data())
        ok, f = cap.read()
        return f if ok else None

    print(f"probe 실행: {args.duration}초, OSC=127.0.0.1:{args.osc_port}")
    t0 = time.monotonic()
    n = 0
    try:
        while time.monotonic() - t0 < args.duration:
            frame = _read()
            if frame is None:
                continue
            svc.run_frame(frame, ts=time.time())
            n += 1
    finally:
        if rs_pipeline is not None:
            rs_pipeline.stop()
        if cap is not None:
            cap.release()

    time.sleep(0.2)  # 마지막 OSC 도착 여유

    snap = rx.snapshot()
    names = rx.all_name_mappings()
    roster = rx.roster()

    print(f"\n=== E2E 결과 ({args.duration:.1f}s, {n} frames sent) ===")
    print(f"수신된 tid 수: {len(snap)}")
    for tid, s in snap.items():
        name = names.get(tid, "(미식별)")
        print(f"  tid={tid} name={name} bbox={s.bbox} kp0={s.keypoints_xy[0]}")
    print(f"roster: {roster}")

    rx.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
