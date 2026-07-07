"""RealSense D455 컬러 스트림 + MediaPipe BlazePose → OSC 브로드캐스터.

live_pose_receiver.py 와 짝을 이루며 별도 프로세스로 실행된다.
D455가 없으면 --camera-index N 로 일반 웹캠 사용도 지원.

실행:
    python -m pipeline.live_pose_sender --port 9000
    python -m pipeline.live_pose_sender --port 9000 --camera-index 0
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def _open_realsense(width: int, height: int, fps: int):
    """pyrealsense2 컬러 파이프라인 시작. 실패 시 예외."""
    import pyrealsense2 as rs  # noqa: WPS433

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    logger.info(f"RealSense pipeline started: {width}x{height}@{fps}fps")
    return pipeline, profile


def _open_webcam(index: int, width: int, height: int, fps: int):
    import cv2  # noqa: WPS433

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture 열기 실패: index={index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    logger.info(f"webcam opened: index={index}")
    return cap


def run(host: str, port: int, source: str, camera_index: int,
        width: int, height: int, fps: int, show_preview: bool,
        model_complexity: int) -> int:
    import cv2  # noqa: WPS433
    import mediapipe as mp  # noqa: WPS433
    from pythonosc.udp_client import SimpleUDPClient  # noqa: WPS433

    from pipeline.live_pose_receiver import LivePoseReceiver  # for OSC address const

    client = SimpleUDPClient(host, port)

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=int(model_complexity),
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ---- 카메라 초기화 -------------------------------------------------
    rs_pipeline = None
    cap = None
    if source == "realsense":
        try:
            rs_pipeline, _ = _open_realsense(width, height, fps)
            # 첫 프레임 도착 확인 (10초 대기). 실패 시 웹캠 폴백.
            import pyrealsense2 as rs  # noqa: WPS433
            try:
                rs_pipeline.wait_for_frames(timeout_ms=10000)
                logger.info("RealSense 첫 프레임 수신 확인")
            except Exception as e:
                logger.error(f"RealSense 프레임 수신 실패({e}). 웹캠(index={camera_index})으로 폴백합니다.")
                try:
                    rs_pipeline.stop()
                except Exception:
                    pass
                rs_pipeline = None
                cap = _open_webcam(camera_index, width, height, fps)
        except Exception as e:
            logger.error(f"RealSense 시작 실패({e}). 웹캠(index={camera_index})으로 폴백합니다.")
            try:
                cap = _open_webcam(camera_index, width, height, fps)
            except Exception as e2:
                logger.error(f"웹캠 폴백도 실패: {e2}")
                return 1
    else:
        cap = _open_webcam(camera_index, width, height, fps)

    def _read_frame_bgr():
        if rs_pipeline is not None:
            frames = rs_pipeline.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                return None
            return np.asanyarray(color.get_data())
        else:
            ok, frame = cap.read()
            if not ok:
                return None
            return frame

    logger.info(f"OSC broadcasting to {host}:{port} (address={LivePoseReceiver.OSC_ADDRESS})")

    n_sent = 0
    n_missed = 0
    t_report = time.monotonic()
    try:
        while True:
            frame = _read_frame_bgr()
            if frame is None:
                n_missed += 1
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = pose.process(rgb)

            has_pose = res.pose_world_landmarks is not None
            if has_pose:
                lms = res.pose_world_landmarks.landmark
                arr = np.array(
                    [[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32
                )
                if arr.shape == (33, 3):
                    payload = [float(time.time()), *arr.flatten().tolist()]
                    client.send_message(LivePoseReceiver.OSC_ADDRESS, payload)
                    n_sent += 1
                else:
                    has_pose = False
                    n_missed += 1
            else:
                n_missed += 1

            if show_preview and cv2 is not None:
                overlay = frame.copy()
                if has_pose and res.pose_landmarks is not None:
                    mp.solutions.drawing_utils.draw_landmarks(
                        overlay,
                        res.pose_landmarks,
                        mp.solutions.pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(0, 255, 0), thickness=2, circle_radius=3),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(0, 200, 255), thickness=2),
                    )
                status_color = (0, 255, 0) if has_pose else (0, 0, 255)
                status_text = "POSE OK" if has_pose else "NO POSE"
                cv2.putText(overlay, status_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                cv2.imshow("live_pose_sender [debug]", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            now = time.monotonic()
            if (now - t_report) >= 2.0:
                logger.info(
                    f"sent={n_sent}, missed={n_missed}, rate={n_sent/(now-t_report):.1f}fps"
                )
                n_sent = 0
                n_missed = 0
                t_report = now
    except KeyboardInterrupt:
        logger.info("Ctrl+C 종료 요청")
    finally:
        pose.close()
        if rs_pipeline is not None:
            rs_pipeline.stop()
        if cap is not None:
            cap.release()
        if show_preview:
            cv2.destroyAllWindows()
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--source", choices=["realsense", "webcam"], default="realsense")
    ap.add_argument("--camera-index", type=int, default=0,
                    help="webcam 모드에서 사용할 인덱스")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--preview", action="store_true", help="OpenCV 미리보기 창 표시")
    ap.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe BlazePose 모델 복잡도 (0=lite, 1=full, 2=heavy)")
    return ap.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    args = parse_args()
    return run(
        host=args.host,
        port=args.port,
        source=args.source,
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        show_preview=args.preview,
        model_complexity=args.model_complexity,
    )


if __name__ == "__main__":
    sys.exit(main())
