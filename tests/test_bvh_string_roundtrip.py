"""Verify build_bvh_string() and BVH.from_string() roundtrip integrity.

Regression test for the live-mirror path: an in-memory BVH built from
MediaPipe landmarks must parse back to the same skeleton and frames as if
we wrote a temp file and used BVH.from_file().
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "AnimatedDrawings"))

from pipeline.bvh_writer import build_bvh_string, write_bvh  # noqa: E402
from animated_drawings.model.bvh import BVH  # noqa: E402


def _synthetic_landmarks(n_frames: int = 3, seed: int = 0) -> np.ndarray:
    """T-pose 근사의 33 landmark 시퀀스 (m 단위). 실제 pose 정확도가 아니라
    파싱 왕복만 검증하므로 값 자체는 아무래도 무방."""
    rng = np.random.default_rng(seed)
    # roughly T-pose: shoulders wide, arms out, legs down
    base = np.zeros((33, 3), dtype=np.float32)
    base[11] = [0.20, 1.40, 0.0]  # LEFT_SHOULDER
    base[12] = [-0.20, 1.40, 0.0]  # RIGHT_SHOULDER
    base[13] = [0.45, 1.40, 0.0]
    base[14] = [-0.45, 1.40, 0.0]
    base[15] = [0.70, 1.40, 0.0]
    base[16] = [-0.70, 1.40, 0.0]
    base[19] = [0.75, 1.40, 0.0]
    base[20] = [-0.75, 1.40, 0.0]
    base[23] = [0.10, 0.90, 0.0]
    base[24] = [-0.10, 0.90, 0.0]
    base[25] = [0.10, 0.45, 0.0]
    base[26] = [-0.10, 0.45, 0.0]
    base[27] = [0.10, 0.05, 0.0]
    base[28] = [-0.10, 0.05, 0.0]
    base[31] = [0.10, 0.02, 0.15]
    base[32] = [-0.10, 0.02, 0.15]
    seq = np.tile(base, (n_frames, 1, 1))
    seq += rng.normal(0, 0.01, size=seq.shape).astype(np.float32)
    return seq


def test_from_string_matches_from_file(tmp_path: Path) -> None:
    seq = _synthetic_landmarks(n_frames=5)
    fps = 30.0

    text = build_bvh_string(seq, fps=fps)
    from_str = BVH.from_string(text, name="test.bvh")

    file_path = tmp_path / "roundtrip.bvh"
    write_bvh(seq, str(file_path), fps=fps, max_fps=None)
    from_file = BVH.from_file(str(file_path))

    assert from_str.frame_max_num == from_file.frame_max_num
    assert abs(from_str.frame_time - from_file.frame_time) < 1e-9
    assert from_str.get_joint_names() == from_file.get_joint_names()
    np.testing.assert_allclose(from_str.pos_data, from_file.pos_data, atol=1e-4)
    np.testing.assert_allclose(from_str.rot_data, from_file.rot_data, atol=1e-4)


def test_single_frame_bvh_parses(tmp_path: Path) -> None:
    """실시간 미러링에서 사용할 1프레임 BVH가 정상 파싱되는지."""
    seq = _synthetic_landmarks(n_frames=1)
    text = build_bvh_string(seq, fps=30.0)
    bvh = BVH.from_string(text, name="live.bvh")

    assert bvh.frame_max_num == 1
    assert bvh.pos_data.shape[0] == 1
    assert bvh.rot_data.shape[0] == 1


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_from_string_matches_from_file(Path(td))
        test_single_frame_bvh_parses(Path(td))
    print("OK: BVH roundtrip tests passed")
