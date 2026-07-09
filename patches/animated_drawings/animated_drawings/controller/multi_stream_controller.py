# LIVE_MIRROR_PATCH: N인 다인 미러링 컨트롤러.

""" MultiStreamController — 4~5명 각각의 이름으로 태그된 캐릭터를
FaceID/OSC로부터 오는 track_id 매핑을 통해 실시간 구동한다. """

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import glfw

from animated_drawings.controller.controller import Controller
from animated_drawings.model.scene import Scene
from animated_drawings.model.animated_drawing import AnimatedDrawing
from animated_drawings.view.window_view import WindowView
from animated_drawings.config import ControllerConfig


class MultiStreamController(Controller):
    """N개 AnimatedDrawing 각각에 name 태그를 부여하고,
    /pose/{tid}/frame + /face/{tid}/name OSC 스트림을 받아 각 캐릭터를 구동.

    scene의 child 순서와 session_config participants 순서가 대응한다는 가정
    (multi_mirror_cli 가 그 순서로 만들어 씬을 구성).
    """

    def __init__(
        self,
        cfg: ControllerConfig,
        scene: Scene,
        view: WindowView,
        *,
        osc_host: str = "127.0.0.1",
        osc_port: int = 9000,
        participant_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__(cfg, scene)
        self.view: WindowView = view
        self.osc_host = osc_host
        self.osc_port = osc_port

        # 프로젝트 루트를 sys.path에 넣어 pipeline.* import 가능하게
        project_root = Path(__file__).resolve().parents[3]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from pipeline.multi_pose_receiver import MultiPoseReceiver  # noqa: E402
        from pipeline.coco17_to_mp33 import coco17_to_mp33  # noqa: E402

        self._receiver = MultiPoseReceiver(host=osc_host, port=osc_port)
        self._coco17_to_mp33 = coco17_to_mp33

        # 각 캐릭터에 name 태그를 부여. participant_names가 있으면 그 순서 사용,
        # 없으면 scene.get_children() 순서 그대로 이름 없이 (spatial 매핑 대체).
        self._characters: List[AnimatedDrawing] = []
        self._names: List[str] = list(participant_names) if participant_names else []
        # tid ↔ name 매핑 캐시: OSC로부터 오는 최신 매핑
        # 시퀀스 스킵 로직
        self._last_seq_by_tid: Dict[int, int] = {}

        glfw.init()
        glfw.set_key_callback(self.view.win, self._on_key)

    # --------- glfw ---------
    def _on_key(self, _win, key: int, _scancode, action, _mods) -> None:
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(self.view.win, True)

    # --------- Controller hooks ---------
    def _is_run_over(self) -> bool:
        return glfw.window_should_close(self.view.win)

    def _prep_for_run_loop(self) -> None:
        self._receiver.start()
        for c in self.scene.get_children():
            if isinstance(c, AnimatedDrawing):
                self._characters.append(c)

        # names 부족 시 nameless slot 채움 (spatial fallback 방지: 항상 name 지정 필수)
        if not self._names:
            self._names = [f"__slot{i}__" for i in range(len(self._characters))]
        elif len(self._names) < len(self._characters):
            self._names.extend(
                f"__slot{i}__" for i in range(len(self._names), len(self._characters))
            )

        # 로그 스팸 억제
        logging.getLogger().setLevel(logging.WARNING)
        logging.warning(
            f"MultiStreamController ready. OSC={self.osc_host}:{self.osc_port} "
            f"chars={len(self._characters)} names={self._names}"
        )

    def _start_run_loop_iteration(self) -> None:
        self.view.clear_window()

    def _tick(self) -> None:
        snap_dict = self._receiver.snapshot()          # dict[tid → PersonPose]
        name_map = self._receiver.all_name_mappings()  # dict[tid → name]
        frame_w, _ = self._receiver.frame_size()
        # 카메라 x → 씬 x 매핑 스케일. mixamo_fff의 char_starting_location이 -0.5 근처이므로
        # ±0.6 정도 범위에서 캐릭터가 화면 안에 남게 조정.
        SCENE_X_SCALE = 0.8

        for char, expected_name in zip(self._characters, self._names):
            # 이 캐릭터에 매핑된 tid 중 가장 신선한(최신 seq) 것 선택.
            # 같은 이름이 여러 tid 에 매핑돼 있을 때 stale entry 로 잘못 잡히지 않도록.
            candidates = [
                (tid, snap_dict[tid])
                for tid, n in name_map.items()
                if n == expected_name and tid in snap_dict
            ]
            if not candidates:
                continue  # 아직 이 사람이 안 잡히면 이전 자세 유지
            matched_tid, snap = max(candidates, key=lambda kv: kv[1].sequence)
            if self._last_seq_by_tid.get(matched_tid) == snap.sequence:
                continue  # 이미 이 프레임 적용
            self._last_seq_by_tid[matched_tid] = snap.sequence

            try:
                # 카메라 bbox 중심 x → 씬 x. character_start_loc 갱신으로 좌우 이동 반영.
                bbox_cx = (snap.bbox[0] + snap.bbox[2]) * 0.5
                # 정규화: 프레임 중앙 = 0, 좌우 끝 = ±1
                norm_x = (bbox_cx / max(float(frame_w), 1.0) - 0.5) * 2.0
                # 이미지 좌우와 씬 좌우가 뷰어 시점에서 같아지도록 부호 유지
                char.retargeter.character_start_loc[0] = float(norm_x * SCENE_X_SCALE)

                # Real depth (RealSense) 가 있으면 함께 넘김 → coco17_to_mp33 이
                # hip-centering 후 실제 z 사용. 없으면 정적 heuristic fallback.
                kp_z = getattr(snap, "keypoints_z", None)
                lm33 = self._coco17_to_mp33(
                    snap.keypoints_xy, snap.bbox,
                    keypoints_z_m=kp_z,
                )
                char.retargeter.update_from_live_landmarks(lm33)
            except Exception as e:
                logging.warning(
                    f"[{expected_name}] update_from_live_landmarks 실패: {e}"
                )

    def _update(self) -> None:
        # LiveStreamController와 동일 패턴: 시간을 0에 고정하고 각 캐릭터 update() 강제 호출
        for ad in self._characters:
            ad.set_time(0.0)
            try:
                ad.update()
            except Exception as e:
                logging.warning(f"animated_drawing.update() 실패: {e}")
        self.scene.update_transforms()

    def _handle_user_input(self) -> None:
        glfw.poll_events()

    def _render(self) -> None:
        self.view.render(self.scene)

    def _finish_run_loop_iteration(self) -> None:
        self.view.swap_buffers()

    def _cleanup_after_run_loop(self) -> None:
        try:
            self._receiver.stop()
        except Exception:
            pass
        self.view.cleanup()

    def run(self) -> None:
        """base Controller.run 을 override — _tick 을 _update 앞으로 이동."""
        self._prep_for_run_loop()
        while not self._is_run_over():
            self._start_run_loop_iteration()
            self._tick()
            self._update()
            self._render()
            self._handle_user_input()
            self._finish_run_loop_iteration()
        self._cleanup_after_run_loop()
