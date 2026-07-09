"""다인 실시간 미러링 vision 서비스.

RealSense/웹캠 → YOLO-pose 다인 트래킹 + SCRFD/AdaFace 얼굴 식별 → OSC 브로드캐스트.

OSC 주소:
    /pose/{track_id}/frame  args = [ts, person_conf, x0,y0,x1,y1,  <17 kp × (x,y,conf)>]
                                    총 1 + 1 + 4 + 17*3 = 57 floats
    /face/{track_id}/name   args = [name_string, confidence_float]  (변화 시에만)
    /session/roster         args = [name1, name2, ...]  (5초마다)

실행:
    conda activate base
    python -m pipeline.multi_pose_sender --face-db output/multi/session1/face_db.pkl
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---- 카메라 헬퍼 ----------------------------------------------------
def _open_realsense(width: int, height: int, fps: int, enable_depth: bool = True):
    """RealSense pipeline 시작. depth 스트림도 켜서 컬러에 정렬된 depth 를 얻는다.

    Returns:
        (pipeline, aligner) — aligner 는 depth→color 정렬용 rs.align 인스턴스. depth 비활성이면 None.
    """
    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    if enable_depth:
        # depth 는 다른 해상도(예: 848x480)를 지원하므로 컬러와 같지 않아도 됨.
        # 여기선 컬러와 동일 해상도로 요청하고, 안 되면 예외로 폴백.
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    pipeline.start(config)
    pipeline.wait_for_frames(timeout_ms=10000)
    aligner = rs.align(rs.stream.color) if enable_depth else None
    return pipeline, aligner


def _open_webcam(index: int, width: int, height: int, fps: int):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else 0)
    if not cap.isOpened():
        raise RuntimeError(f"webcam index={index} open 실패")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


# ---- 데이터 구조 ----------------------------------------------------
@dataclass
class PersonDetection:
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    conf: float
    keypoints_xy: np.ndarray  # (17, 2)
    keypoints_conf: np.ndarray  # (17,)
    keypoints_z: np.ndarray = field(default_factory=lambda: np.zeros(17, dtype=np.float32))  # meter, camera Z


@dataclass
class FaceMatch:
    face_bbox: Tuple[float, float, float, float]
    landmarks_5pt: np.ndarray  # (5, 2)
    person_track_id: int  # matched YOLO tid


def _bbox_contains(person_bbox: Sequence[float], point: Tuple[float, float]) -> bool:
    x1, y1, x2, y2 = person_bbox
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def _face_center(face_bbox: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = face_bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _sample_depth_at_keypoints(
    depth_m: np.ndarray,          # (H, W) float32 미터 단위
    keypoints_xy: np.ndarray,     # (17, 2) 픽셀 좌표
    patch: int = 5,
) -> np.ndarray:
    """각 keypoint 위치에서 depth 를 patch×patch 중앙값으로 샘플. 무효(0)는 NaN."""
    h, w = depth_m.shape[:2]
    half = patch // 2
    out = np.full(keypoints_xy.shape[0], np.nan, dtype=np.float32)
    for i in range(keypoints_xy.shape[0]):
        x = int(round(float(keypoints_xy[i, 0])))
        y = int(round(float(keypoints_xy[i, 1])))
        x1 = max(0, x - half); x2 = min(w, x + half + 1)
        y1 = max(0, y - half); y2 = min(h, y + half + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        patch_vals = depth_m[y1:y2, x1:x2]
        valid = patch_vals[patch_vals > 0]
        if valid.size == 0:
            continue
        out[i] = float(np.median(valid))
    return out


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _score_face_to_person(face_bbox: Sequence[float],
                          person_bbox: Sequence[float]) -> float:
    """얼굴 bbox 를 person bbox 에 얼마나 잘 대응시킬 수 있는지 점수화.

    조건:
    1) 얼굴 중심이 person bbox 안에 있어야 함 (아니면 0)
    2) 얼굴은 person 상단 30% 안에 있어야 함 (아니면 감점)
    3) 얼굴 크기가 person 대비 합리적 비율 (~1/20~1/6)

    Returns:
        점수(0~1). 클수록 좋은 매치.
    """
    fx1, fy1, fx2, fy2 = face_bbox
    px1, py1, px2, py2 = person_bbox
    fcx = (fx1 + fx2) * 0.5
    fcy = (fy1 + fy2) * 0.5

    # 1) 중심 포함 조건
    if not (px1 <= fcx <= px2 and py1 <= fcy <= py2):
        return 0.0

    person_h = max(py2 - py1, 1.0)
    person_w = max(px2 - px1, 1.0)
    face_h = max(fy2 - fy1, 1.0)
    face_w = max(fx2 - fx1, 1.0)

    # 2) 얼굴은 person 상단 (0~35%) 부근이어야
    rel_y = (fcy - py1) / person_h
    top_score = max(0.0, 1.0 - max(0.0, rel_y - 0.35) / 0.5)  # 상단 근처면 1, 벗어날수록 감점

    # 3) 얼굴 세로 크기가 person 세로의 5~25% 범위
    size_ratio = face_h / person_h
    if size_ratio < 0.02 or size_ratio > 0.5:
        size_score = 0.1
    else:
        # 0.10 부근이 최적
        size_score = 1.0 - min(abs(size_ratio - 0.12) / 0.20, 0.9)

    # 4) 가로 정렬 (얼굴 중심이 person 가로 중앙 근처)
    rel_x = abs((fcx - (px1 + px2) * 0.5) / (person_w * 0.5))
    x_score = max(0.0, 1.0 - rel_x)

    return float(top_score * 0.5 + size_score * 0.3 + x_score * 0.2)


# ---- 메인 vision 서비스 --------------------------------------------
class VisionService:
    def __init__(
        self,
        yolo_model: str,
        yolo_tracker: str,
        yolo_conf: float,
        face_db_path: Path,
        similarity_threshold: float,
        reverify_interval: float,
        osc_host: str,
        osc_port: int,
        *,
        smoother_min_cutoff: float = 1.0,
        smoother_beta: float = 0.007,
        enable_smoother: bool = True,
        pose_backend: str = "yolo",
        rtmpose_model: Optional[str] = None,
        rtmpose_device: str = "cuda",
    ) -> None:
        from ultralytics import YOLO
        from pythonosc.udp_client import SimpleUDPClient
        from pipeline.pose_smoother import MultiPoseSmoother

        self.yolo = YOLO(yolo_model)
        self.yolo_tracker = yolo_tracker
        self.yolo_conf = yolo_conf
        self.pose_backend = pose_backend

        # RTMPose ONNX backend (선택). YOLO는 detect+track 만 담당.
        self.rtmpose = None
        if pose_backend == "rtmpose":
            from pipeline.rtmpose_onnx import RTMPoseEstimator
            self.rtmpose = RTMPoseEstimator(
                onnx_model=rtmpose_model, device=rtmpose_device,
            )
            logger.info(
                f"RTMPose backend 활성. keypoints=COCO 17. "
                f"YOLO는 person detect/track만 담당."
            )

        # 다인 pose 스무더 (One Euro filter). tid × 17 keypoint × (x,y) + bbox 4개.
        self.smoother: Optional[MultiPoseSmoother] = (
            MultiPoseSmoother(min_cutoff=smoother_min_cutoff, beta=smoother_beta)
            if enable_smoother else None
        )

        # 벤더 어댑터 — 반드시 stable_id 시스템보다 먼저 초기화 (self.registered 참조)
        from pipeline.face_id_client import FaceIdClient
        self.faceid = FaceIdClient(db_path=face_db_path,
                                   similarity_threshold=similarity_threshold)
        self.registered = self.faceid.list_registered()
        logger.info(f"FaceDB 등록 인원: {self.registered}")

        # === Stable ID 시스템 ===
        # 등록된 참가자 이름에 영구 ID(1, 2, ...)를 배정.
        # YOLO tid 는 사람이 프레임에서 나갔다 오면 바뀌지만, stable_id 는 얼굴 인식으로
        # 항상 같은 사람에게 유지됨. 다운스트림(receiver/controller)은 stable_id 만 봄.
        self.stable_id_by_name: Dict[str, int] = {
            name: idx + 1 for idx, name in enumerate(sorted(self.registered))
        }
        # yolo_tid → stable_id 매핑 (얼굴 인식으로 채워짐)
        self.stable_by_yolo: Dict[int, int] = {}
        # stable_id → 현재 부여된 name (registered와 사실상 같지만 명시적으로 유지)
        self.name_by_stable: Dict[int, str] = {
            sid: name for name, sid in self.stable_id_by_name.items()
        }
        # 아직 얼굴 인식 안 된 사람의 임시 브로드캐스트 ID = 이 오프셋 + yolo_tid
        self.UNKNOWN_ID_OFFSET = 10000

        self.reverify_interval = float(reverify_interval)
        self.osc = SimpleUDPClient(osc_host, osc_port)
        self.osc_host = osc_host
        self.osc_port = osc_port

        # 상태
        self.identified: Dict[int, str] = {}          # track_id → name
        self.last_verified: Dict[int, float] = {}     # track_id → monotonic ts
        self._last_roster_broadcast: float = 0.0
        self._frame_counter: int = 0

    # ------------------------------------------------------------------
    def run_frame(self, frame_bgr: np.ndarray, ts: float,
                  preview: bool = False,
                  depth_m: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        # 1) YOLO 다인 트래킹 — bbox + track_id 획득
        # classes=[0] : COCO person 만 (detect-only 모델일 때는 무해, pose 모델이면 클래스 필터가 무시될 수도 있음)
        results = self.yolo.track(
            frame_bgr, persist=True, tracker=self.yolo_tracker,
            conf=self.yolo_conf, classes=[0], verbose=False,
        )
        r = results[0]

        # 사람 bbox + track_id 수집
        raw_tracks: List[Tuple[int, Tuple[float, float, float, float], float]] = []
        raw_kp_from_yolo: List[Optional[Tuple[np.ndarray, np.ndarray]]] = []
        if r.boxes is not None and r.boxes.id is not None:
            for i in range(len(r.boxes)):
                tid = int(r.boxes.id[i].item())
                x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                conf = float(r.boxes.conf[i].item())
                raw_tracks.append((tid, (x1, y1, x2, y2), conf))
                if r.keypoints is not None and self.pose_backend == "yolo":
                    kp_xy = r.keypoints.xy[i].cpu().numpy().astype(np.float32)
                    kp_conf = (
                        r.keypoints.conf[i].cpu().numpy().astype(np.float32)
                        if r.keypoints.conf is not None
                        else np.ones(17, dtype=np.float32)
                    )
                    raw_kp_from_yolo.append((kp_xy, kp_conf))
                else:
                    raw_kp_from_yolo.append(None)

        # 2) RTMPose backend 이면 person crop별 keypoint 재계산
        rtmpose_kp: Optional[np.ndarray] = None
        rtmpose_sc: Optional[np.ndarray] = None
        if self.pose_backend == "rtmpose" and raw_tracks and self.rtmpose is not None:
            bboxes = [t[1] for t in raw_tracks]
            try:
                rtmpose_kp, rtmpose_sc = self.rtmpose.infer(frame_bgr, bboxes)
            except Exception:
                logger.exception("RTMPose 추론 실패 — 이 프레임 스킵")
                rtmpose_kp = None
                rtmpose_sc = None

        # 3) PersonDetection 리스트 조립
        people: List[PersonDetection] = []
        for idx, (tid, bbox, conf) in enumerate(raw_tracks):
            if self.pose_backend == "rtmpose":
                if rtmpose_kp is None or idx >= rtmpose_kp.shape[0]:
                    continue
                kp_xy = rtmpose_kp[idx]
                kp_conf = rtmpose_sc[idx] if rtmpose_sc is not None else np.ones(17, dtype=np.float32)
            else:
                if raw_kp_from_yolo[idx] is None:
                    continue
                kp_xy, kp_conf = raw_kp_from_yolo[idx]
            if kp_xy.shape != (17, 2):
                continue
            # RealSense depth 가 함께 오면 keypoint 위치의 depth 를 샘플.
            # (17,) 미터. NaN 은 무효.
            if depth_m is not None:
                kp_z = _sample_depth_at_keypoints(depth_m, kp_xy)
            else:
                kp_z = np.zeros(17, dtype=np.float32)  # 웹캠은 depth 없음
            people.append(PersonDetection(
                track_id=tid, bbox=bbox, conf=conf,
                keypoints_xy=kp_xy.astype(np.float32),
                keypoints_conf=kp_conf.astype(np.float32),
                keypoints_z=kp_z.astype(np.float32),
            ))
        active_tids = {p.track_id for p in people}

        # 스무딩: One Euro 필터로 keypoint + bbox + z 흔들림 감쇠
        if self.smoother is not None and people:
            t_now = time.monotonic()
            for i, p in enumerate(people):
                kp_s, bbox_s, kp_z_s = self.smoother.smooth(
                    p.track_id, p.keypoints_xy, p.bbox, t_now,
                    kp_z=p.keypoints_z,
                )
                people[i] = PersonDetection(
                    track_id=p.track_id, bbox=bbox_s, conf=p.conf,
                    keypoints_xy=kp_s, keypoints_conf=p.keypoints_conf,
                    keypoints_z=(kp_z_s if kp_z_s is not None else p.keypoints_z),
                )
            self.smoother.prune(active_tids)

        # 2) pose 브로드캐스트 — stable_id (등록된 사람) 또는 UNKNOWN 오프셋 (미식별).
        #    페이로드: [ts, conf, x1, y1, x2, y2, kp0.x, kp0.y, kp0.c, kp0.z, ...]
        #    kp_i.z 는 카메라 depth (m). NaN 은 0.0 으로 인코딩(수신부에서 fallback).
        import math
        for p in people:
            stable = self.stable_by_yolo.get(p.track_id)
            broadcast_id = stable if stable is not None else (
                self.UNKNOWN_ID_OFFSET + p.track_id
            )
            payload: List[float] = [ts, p.conf, p.bbox[0], p.bbox[1], p.bbox[2], p.bbox[3]]
            for j in range(17):
                payload.append(float(p.keypoints_xy[j, 0]))
                payload.append(float(p.keypoints_xy[j, 1]))
                payload.append(float(p.keypoints_conf[j]))
                zj = float(p.keypoints_z[j])
                payload.append(0.0 if math.isnan(zj) else zj)
            self.osc.send_message(f"/pose/{broadcast_id}/frame", payload)

        # 3) 얼굴 인식이 필요한 tid만 결정
        needs_identify: Set[int] = set()
        now = time.monotonic()

        # 교차 감지: person bbox 간 IoU 가 큰 tid 는 짧은 주기로 재검증
        overlap_tids: Set[int] = set()
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                if _bbox_iou(people[i].bbox, people[j].bbox) > 0.25:
                    overlap_tids.add(people[i].track_id)
                    overlap_tids.add(people[j].track_id)

        for tid in active_tids:
            if tid not in self.identified:
                needs_identify.add(tid)
            else:
                elapsed = now - self.last_verified.get(tid, 0.0)
                effective_interval = (
                    min(self.reverify_interval, 1.0)  # 겹침 시엔 최대 1초 간격
                    if tid in overlap_tids else self.reverify_interval
                )
                if elapsed > effective_interval:
                    needs_identify.add(tid)

        if needs_identify:
            self._identify_faces(frame_bgr, people, needs_identify, now)

        # 4) 사라진 yolo_tid 정리 — stable_by_yolo 도 함께.
        #    stable_id 자체는 등록된 사람에게 계속 유지 (다음에 재등장 시 재바인딩).
        stale = [t for t in self.identified.keys() if t not in active_tids]
        for t in stale:
            del self.identified[t]
            self.last_verified.pop(t, None)
        stale_yolo = [t for t in self.stable_by_yolo.keys() if t not in active_tids]
        for t in stale_yolo:
            self.stable_by_yolo.pop(t, None)

        # 5) roster + 프레임 크기 주기 브로드캐스트 (5초마다)
        if (now - self._last_roster_broadcast) >= 5.0:
            self.osc.send_message("/session/roster", self.registered)
            self.osc.send_message(
                "/session/frame_size",
                [int(frame_bgr.shape[1]), int(frame_bgr.shape[0])],
            )
            self._last_roster_broadcast = now

        self._frame_counter += 1

        # 6) 옵션: 미리보기 창용 오버레이 생성
        if preview:
            overlay = frame_bgr.copy()
            # bbox + keypoints + 라벨을 직접 그림 (backend 무관)
            for p in people:
                name = self.identified.get(p.track_id)
                stable = self.stable_by_yolo.get(p.track_id)
                label = f"yolo={p.track_id}"
                if stable is not None:
                    label += f" · stable={stable}"
                if name and name != "Unknown":
                    label += f" · {name}"
                x1, y1, x2, y2 = (int(v) for v in p.bbox)
                # 등록된 사람은 초록, 미식별은 주황, Unknown은 빨강
                if name and name != "Unknown":
                    color = (0, 255, 0)
                elif name == "Unknown":
                    color = (0, 0, 255)
                else:
                    color = (0, 200, 255)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(overlay, label, (x1, max(y1 - 10, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                # 스무딩된 keypoint 그리기 (COCO 17). conf 낮은 것은 건너뜀
                for j in range(17):
                    if p.keypoints_conf[j] < 0.3:
                        continue
                    kx, ky = int(p.keypoints_xy[j, 0]), int(p.keypoints_xy[j, 1])
                    cv2.circle(overlay, (kx, ky), 3, (0, 255, 255), -1)
                # 뼈대 연결 (COCO 17 표준 pairs)
                bones = [
                    (5, 7), (7, 9), (6, 8), (8, 10),           # arms
                    (11, 13), (13, 15), (12, 14), (14, 16),     # legs
                    (5, 6), (11, 12), (5, 11), (6, 12),         # torso
                    (0, 5), (0, 6),                              # neck→shoulders
                ]
                for a, b in bones:
                    if p.keypoints_conf[a] < 0.3 or p.keypoints_conf[b] < 0.3:
                        continue
                    pa = (int(p.keypoints_xy[a, 0]), int(p.keypoints_xy[a, 1]))
                    pb = (int(p.keypoints_xy[b, 0]), int(p.keypoints_xy[b, 1]))
                    cv2.line(overlay, pa, pb, color, 2)
            cv2.putText(
                overlay,
                f"n={len(people)} backend={self.pose_backend}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2,
            )
            return overlay
        return None

    def _identify_faces(
        self,
        frame_bgr: np.ndarray,
        people: List[PersonDetection],
        needs_identify: Set[int],
        now: float,
    ) -> None:
        try:
            faces = self.faceid.detector.detect(frame_bgr)
        except Exception:
            logger.exception("SCRFD detect 실패")
            return
        if not faces:
            if len(people) >= 2:
                logger.debug("faces=0 while people=%d (occlusion 가능)", len(people))
            return

        # 1) 점수 기반 face↔person 매칭. Greedy 로 최고점 쌍부터 확정.
        pairs: list = []
        for face in faces:
            fb = face.bbox.tolist()
            for p in people:
                s = _score_face_to_person(fb, p.bbox)
                if s > 0.15:
                    pairs.append((s, face, p))
        pairs.sort(key=lambda x: x[0], reverse=True)

        used_tids: Set[int] = set()
        used_faces: Set[int] = set()
        for score_s, face, person in pairs:
            fid = id(face)
            if person.track_id in used_tids or fid in used_faces:
                continue
            used_tids.add(person.track_id)
            used_faces.add(fid)
            if person.track_id not in needs_identify:
                continue
            try:
                name, score = self.faceid.identify_face_crop(frame_bgr, face.landmarks)
            except Exception:
                logger.exception(f"identify_face_crop 실패 tid={person.track_id}")
                continue

            self.identified[person.track_id] = name
            self.last_verified[person.track_id] = now

            if name == "Unknown":
                continue
            new_stable = self.stable_id_by_name.get(name)
            if new_stable is None:
                # DB에 있는데 stable_id_by_name엔 없음 = 등록 이후 참가자가 늘어난 케이스
                logger.warning(f"[identify] {name} 에게 stable_id 없음")
                continue

            # yolo_tid → stable_id 매핑 갱신.
            # 만약 다른 yolo_tid 가 같은 stable_id 를 이미 가리키고 있었다면
            # (이 사람이 프레임 밖으로 나갔다 돌아온 경우 등), 이전 매핑을 해제한다.
            prev_yolo_for_stable = None
            for other_yolo, sid in list(self.stable_by_yolo.items()):
                if sid == new_stable and other_yolo != person.track_id:
                    prev_yolo_for_stable = other_yolo
                    del self.stable_by_yolo[other_yolo]
                    logger.info(
                        f"[stable-id] {name}(stable={new_stable}) 소유권 "
                        f"yolo={other_yolo} → yolo={person.track_id}"
                    )
            # 새 매핑
            prev_stable_for_yolo = self.stable_by_yolo.get(person.track_id)
            self.stable_by_yolo[person.track_id] = new_stable

            # /face/{stable_id}/name — 등록된 사람 브로드캐스트. 최초 등록/재확정 시 재발신.
            if prev_stable_for_yolo != new_stable or prev_yolo_for_stable is not None:
                self.osc.send_message(
                    f"/face/{new_stable}/name",
                    [str(name), float(score)],
                )
                logger.info(
                    f"[identify] yolo={person.track_id} → {name} "
                    f"(stable_id={new_stable}, face_score={score:.3f}, "
                    f"match={score_s:.2f})"
                )


# ---- CLI ------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["realsense", "webcam"], default="realsense")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--yolo-model", default="yolo11n-pose.pt",
                    help="YOLO 모델. pose_backend=rtmpose 시엔 detect-only "
                         "모델(yolo11n.pt)이 조금 더 빠름")
    ap.add_argument("--yolo-tracker", default="botsort.yaml")
    ap.add_argument("--yolo-conf", type=float, default=0.3)
    ap.add_argument("--pose-backend", choices=["yolo", "rtmpose"], default="yolo",
                    help="keypoint 추출 방식. rtmpose 는 YOLO detect+track 위에 RTMPose ONNX 을 얹음")
    ap.add_argument("--rtmpose-model", default=None,
                    help="RTMPose ONNX 경로. 비우면 vendored/rtmpose/models 또는 "
                         "rtmlib 캐시에서 자동 탐색")
    ap.add_argument("--rtmpose-device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--face-db", required=True,
                    help="이미 등록된 FaceDatabase pickle 경로")
    ap.add_argument("--similarity-threshold", type=float, default=0.45)
    ap.add_argument("--reverify-interval", type=float, default=5.0)
    ap.add_argument("--osc-host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=9000)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--preview", action="store_true",
                    help="YOLO 스켈레톤 + 얼굴이름 오버레이가 있는 OpenCV 창 표시")
    ap.add_argument("--no-smooth", action="store_true",
                    help="One Euro 스무딩 비활성화 (원본 흔들리는 keypoints 그대로 방송)")
    ap.add_argument("--smoother-cutoff", type=float, default=1.0,
                    help="One Euro min_cutoff (작을수록 강한 스무딩, 기본 1.0)")
    ap.add_argument("--smoother-beta", type=float, default=0.007,
                    help="One Euro beta (클수록 빠른 움직임에 민감, 기본 0.007)")
    return ap.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    here = Path(__file__).resolve().parent.parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    args = parse_args()
    svc = VisionService(
        yolo_model=args.yolo_model,
        yolo_tracker=args.yolo_tracker,
        yolo_conf=args.yolo_conf,
        face_db_path=Path(args.face_db),
        similarity_threshold=args.similarity_threshold,
        reverify_interval=args.reverify_interval,
        osc_host=args.osc_host,
        osc_port=args.osc_port,
        enable_smoother=not args.no_smooth,
        smoother_min_cutoff=args.smoother_cutoff,
        smoother_beta=args.smoother_beta,
        pose_backend=args.pose_backend,
        rtmpose_model=args.rtmpose_model,
        rtmpose_device=args.rtmpose_device,
    )

    rs_pipeline = None
    rs_aligner = None
    depth_scale = 1.0
    cap = None
    if args.source == "realsense":
        try:
            rs_pipeline, rs_aligner = _open_realsense(args.width, args.height, args.fps)
            # depth scale (raw uint16 → meters)
            import pyrealsense2 as rs
            profile = rs_pipeline.get_active_profile()
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = float(depth_sensor.get_depth_scale())
            logger.info(f"RealSense 첫 프레임 수신. depth_scale={depth_scale}")
        except Exception as e:
            logger.error(f"RealSense 실패 ({e}). 웹캠으로 폴백.")
            if rs_pipeline is not None:
                try:
                    rs_pipeline.stop()
                except Exception:
                    pass
                rs_pipeline = None
                rs_aligner = None
            cap = _open_webcam(args.camera_index, args.width, args.height, args.fps)
    else:
        cap = _open_webcam(args.camera_index, args.width, args.height, args.fps)

    def _read_frame():
        """Returns (color_bgr, depth_m or None)."""
        if rs_pipeline is not None:
            frames = rs_pipeline.wait_for_frames()
            if rs_aligner is not None:
                frames = rs_aligner.process(frames)
            color = frames.get_color_frame()
            if not color:
                return None, None
            color_np = np.asanyarray(color.get_data())
            depth_np: Optional[np.ndarray] = None
            depth = frames.get_depth_frame() if rs_aligner is not None else None
            if depth:
                raw = np.asanyarray(depth.get_data())  # uint16
                depth_np = (raw.astype(np.float32) * depth_scale)  # meters
            return color_np, depth_np
        ok, frame = cap.read()
        return (frame if ok else None), None

    logger.info(
        f"vision service running. OSC→{args.osc_host}:{args.osc_port}, "
        f"reverify={args.reverify_interval}s, threshold={args.similarity_threshold}"
    )
    t0 = time.monotonic()
    n = 0
    try:
        while True:
            if args.duration > 0 and (time.monotonic() - t0) >= args.duration:
                break
            frame, depth = _read_frame()
            if frame is None:
                continue
            overlay = svc.run_frame(frame, ts=time.time(), preview=args.preview,
                                    depth_m=depth)
            n += 1
            if args.preview and overlay is not None:
                cv2.imshow("multi_pose_sender [debug]", overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        logger.info("Ctrl+C 종료")
    finally:
        if rs_pipeline is not None:
            rs_pipeline.stop()
        if cap is not None:
            cap.release()
        if args.preview:
            cv2.destroyAllWindows()

    dt = time.monotonic() - t0
    logger.info(f"done: {n} frames in {dt:.1f}s (~{n/max(dt,1e-6):.1f} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
