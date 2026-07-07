"""AnimatedDrawings 공식 fix_annotations Flask 도구 래퍼.

`AnimatedDrawings/examples/fix_annotations.py` 는 char_cfg.yaml(스켈레톤·마스크)을
브라우저에서 보정할 수 있는 작은 Flask 앱이다. 이 모듈은 그 앱을 자식 프로세스로
띄우고 정지하는 헬퍼를 제공한다.

특이사항:
    fix_annotations.py 는 `template_folder='./fixer_app/'` (상대경로)를 사용하므로
    반드시 cwd=`AnimatedDrawings/examples`에서 실행해야 한다.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)


def find_latest_char_dir(output_root: str = "./output") -> Optional[Path]:
    """output/<timestamp>/char/ 중 가장 최근의 것을 반환. 없으면 None."""
    root = Path(output_root)
    if not root.exists():
        return None
    candidates = []
    for session in root.iterdir():
        if not session.is_dir():
            continue
        char_dir = session / "char"
        if (char_dir / "char_cfg.yaml").exists():
            candidates.append(char_dir)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class AnnotationFixerServer:
    """fix_annotations.py 를 자식 프로세스로 관리. 컨텍스트 매니저로도 사용 가능."""

    def __init__(self, char_dir: str, port: int = 5050):
        self.char_dir = Path(char_dir).resolve()
        self.port = int(port)
        self.process: Optional[subprocess.Popen] = None

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}"

    def is_running(self) -> bool:
        try:
            r = requests.get(self.url, timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    def start(self, wait_ready: bool = True, timeout: int = 15) -> bool:
        if self.is_running():
            logger.info(f"주석 수정 서버 이미 실행 중: {self.url}")
            return True

        cfg_path = self.char_dir / "char_cfg.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"char_cfg.yaml 없음: {cfg_path}. 캐릭터 검출을 먼저 수행하세요."
            )

        project_root = Path(__file__).resolve().parent.parent
        examples_dir = project_root / "AnimatedDrawings" / "examples"
        script = examples_dir / "fix_annotations.py"
        if not script.exists():
            raise FileNotFoundError(f"fix_annotations.py 없음: {script}")

        cmd = [
            sys.executable,
            str(script),
            str(self.char_dir),
            "--port", str(self.port),
        ]
        logger.info(f"주석 수정 서버 기동: {' '.join(cmd)} (cwd={examples_dir})")
        # template_folder 의 상대경로 때문에 examples_dir 에서 실행해야 함
        self.process = subprocess.Popen(cmd, cwd=str(examples_dir))

        if not wait_ready:
            return True
        return self._wait_for_ready(timeout)

    def _wait_for_ready(self, timeout: int) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            if self.is_running():
                logger.info(f"주석 수정 서버 준비 완료: {self.url}")
                return True
            time.sleep(0.5)
        logger.error("주석 수정 서버 기동 시간 초과")
        return False

    def open_browser(self) -> None:
        try:
            webbrowser.open(self.url)
        except Exception as e:
            logger.warning(f"브라우저 열기 실패: {e}")

    def stop(self) -> None:
        if self.process is None:
            return
        try:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        except Exception as e:
            logger.warning(f"주석 수정 서버 정지 오류: {e}")
        finally:
            self.process = None
            logger.info("주석 수정 서버 정지")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
