"""M2 검증 스크립트: RealSense D455 + Ultralytics YOLO-pose 다인 트래킹.

실시간으로 각 사람의 track_id + COCO 17 keypoints + person bbox를 콘솔 출력.

사용:
    conda activate base
    python scripts/yolo_pose_probe.py                      # 기본 (yolo11n-pose.pt, D455)
    python scripts/yolo_pose_probe.py --source webcam       # 웹캠
    python scripts/yolo_pose_probe.py --model yolov8n-pose.pt
    python scripts/yolo_pose_probe.py --show                # OpenCV 오버레이 창

`Q` 종료.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _setup_paths() -> None:
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


def _open_realsense(width: int, height: int, fps: int):
    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    logger.info(f"RealSense started: {width}x{height}@{fps}fps")
    return pipeline, profile


def _open_webcam(index: int, width: int, height: int, fps: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        raise RuntimeError(f"webcam index={index} open 실패")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    logger.info(f"webcam opened index={index}")
    return cap


COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _setup_paths()

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["realsense", "webcam"], default="realsense")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument(
        "--model", default="yolo11n-pose.pt",
        help="Ultralytics pose 모델 (yolo11n-pose.pt, yolov8n-pose.pt 등). "
             "없으면 자동 다운로드."
    )
    ap.add_argument("--tracker", default="botsort.yaml",
                    help="Ultralytics tracker yaml (botsort.yaml, bytetrack.yaml)")
    ap.add_argument("--conf", type=float, default=0.3, help="detection confidence")
    ap.add_argument("--show", action="store_true", help="OpenCV 오버레이 창 표시")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="자동 종료 시간(초). 0이면 무제한(Q로 종료).")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    logger.info(f"model loaded: {args.model}")

    rs_pipeline = None
    cap = None
    if args.source == "realsense":
        try:
            rs_pipeline, _ = _open_realsense(args.width, args.height, args.fps)
            import pyrealsense2 as rs
            rs_pipeline.wait_for_frames(timeout_ms=10000)
            logger.info("RealSense 첫 프레임 수신")
        except Exception as e:
            logger.error(f"RealSense 실패 ({e}). 웹캠으로 폴백.")
            if rs_pipeline is not None:
                try:
                    rs_pipeline.stop()
                except Exception:
                    pass
                rs_pipeline = None
            cap = _open_webcam(args.camera_index, args.width, args.height, args.fps)
    else:
        cap = _open_webcam(args.camera_index, args.width, args.height, args.fps)

    def _read_frame():
        if rs_pipeline is not None:
            frames = rs_pipeline.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                return None
            return np.asanyarray(color.get_data())
        ok, frame = cap.read()
        return frame if ok else None

    logger.info(f"tracking start (tracker={args.tracker}, conf={args.conf})")
    t0 = time.monotonic()
    n = 0
    try:
        while True:
            if args.duration > 0 and (time.monotonic() - t0) >= args.duration:
                break

            frame = _read_frame()
            if frame is None:
                continue

            results = model.track(
                frame, persist=True, tracker=args.tracker, conf=args.conf, verbose=False
            )
            r = results[0]

            print(f"--- frame {n} ---")
            if r.boxes is None or r.boxes.id is None:
                print("  (no track)")
            else:
                boxes = r.boxes
                kpts = r.keypoints
                for i in range(len(boxes)):
                    tid = int(boxes.id[i].item())
                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                    conf = float(boxes.conf[i].item())
                    kp_xy = kpts.xy[i].tolist() if kpts is not None else []
                    kp_conf = kpts.conf[i].tolist() if kpts is not None and kpts.conf is not None else []
                    print(
                        f"  tid={tid} bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                        f"person_conf={conf:.2f} kpts={len(kp_xy)}"
                    )
                    if kp_xy and n % 30 == 0:  # 30프레임마다 keypoint 세부 출력
                        for j, (name, xy, kc) in enumerate(
                            zip(COCO_KEYPOINT_NAMES, kp_xy, kp_conf or [0.0] * len(kp_xy))
                        ):
                            print(f"    {j:2d} {name:16s} ({xy[0]:6.1f}, {xy[1]:6.1f}) conf={kc:.2f}")

            if args.show:
                overlay = r.plot()
                cv2.imshow("yolo_pose_probe", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            n += 1
    except KeyboardInterrupt:
        logger.info("Ctrl+C 종료")
    finally:
        if rs_pipeline is not None:
            rs_pipeline.stop()
        if cap is not None:
            cap.release()
        if args.show:
            cv2.destroyAllWindows()

    dt = time.monotonic() - t0
    logger.info(f"done: {n} frames in {dt:.1f}s (~{n/max(dt,1e-6):.1f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
