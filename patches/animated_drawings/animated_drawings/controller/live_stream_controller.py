# LIVE_MIRROR_PATCH: real-time OSC-driven controller for pose mirroring.

""" Live Stream Controller — mirror user's pose in real time via OSC. """

from __future__ import annotations

import logging
import time
from typing import Optional

import glfw

from animated_drawings.controller.controller import Controller
from animated_drawings.model.scene import Scene
from animated_drawings.model.animated_drawing import AnimatedDrawing
from animated_drawings.view.window_view import WindowView
from animated_drawings.config import ControllerConfig


class LiveStreamController(Controller):
    """Real-time controller.

    Runs a GLFW window like ``InteractiveController`` but replaces
    time-based playback with an OSC pose stream. Each frame:

    1. Poll ``LivePoseReceiver`` for the latest 33-landmark snapshot.
    2. If a new snapshot arrived since last render, call
       ``retargeter.update_from_live_landmarks(...)`` on each character.
    3. Force scene time to zero so ``get_retargeted_frame_data`` reads
       frame index 0 of the just-rebuilt caches.
    """

    def __init__(self, cfg: ControllerConfig, scene: Scene, view: WindowView,
                 osc_host: str = "127.0.0.1", osc_port: int = 9000) -> None:
        super().__init__(cfg, scene)
        self.view: WindowView = view
        self.osc_host = osc_host
        self.osc_port = osc_port

        # deferred import so the fork does not hard-require pipeline package
        import sys
        from pathlib import Path
        project_root = Path(__file__).resolve().parents[3]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from pipeline.live_pose_receiver import LivePoseReceiver  # noqa: E402

        self._receiver = LivePoseReceiver(host=osc_host, port=osc_port)
        self._last_seen_seq: int = -1
        self._last_landmarks = None  # cached for stale-frame reuse
        self._characters: list = []

        glfw.init()
        glfw.set_key_callback(self.view.win, self._on_key)

    def _on_key(self, _win, key: int, _scancode, action, _mods) -> None:
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(self.view.win, True)

    def _prep_for_run_loop(self) -> None:
        self._receiver.start()
        # collect all AnimatedDrawing children of the scene once
        for c in self.scene.get_children():
            if isinstance(c, AnimatedDrawing):
                self._characters.append(c)
        # Retargeter가 매 프레임 _compute_depths() 등에서 남기는 INFO 로그가
        # 30fps로 쏟아지므로 라이브 모드에서는 root 로거 레벨을 올린다.
        logging.getLogger().setLevel(logging.WARNING)
        logging.warning(
            f"LiveStreamController ready. Listening OSC on "
            f"{self.osc_host}:{self.osc_port}. Characters={len(self._characters)}"
        )

    def _is_run_over(self) -> bool:
        return glfw.window_should_close(self.view.win)

    def _start_run_loop_iteration(self) -> None:
        self.view.clear_window()

    def _tick(self) -> None:
        snap = self._receiver.get_latest_fresh(max_age=1.0)
        if snap is None:
            # no fresh pose: keep last landmarks (freeze) rather than snap to T-pose
            return

        if snap.sequence == self._last_seen_seq:
            return  # already applied this frame

        self._last_seen_seq = snap.sequence
        self._last_landmarks = snap.landmarks

        for ad in self._characters:
            try:
                ad.retargeter.update_from_live_landmarks(snap.landmarks)
            except Exception as e:
                logging.warning(f"live landmark update failed: {e}")

    def _update(self) -> None:
        # 캐릭터의 TimeManager.update()를 강제 호출: 시간은 0에 고정하되
        # AnimatedDrawing.update()가 retargeter의 프레임 0 데이터를 읽어
        # rig와 mesh를 갱신하도록 한다.
        for ad in self._characters:
            ad.set_time(0.0)
            try:
                ad.update()
            except Exception as e:
                logging.warning(f"animated_drawing.update() failed: {e}")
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
        """Override run() so we can drive _tick before _update each iteration.
        Base Controller.run() puts _update before _tick which is wrong for us —
        we need to inject fresh landmarks *before* the scene updates transforms.
        """
        self._prep_for_run_loop()
        while not self._is_run_over():
            self._start_run_loop_iteration()
            self._tick()
            self._update()
            self._render()
            self._handle_user_input()
            self._finish_run_loop_iteration()
        self._cleanup_after_run_loop()
