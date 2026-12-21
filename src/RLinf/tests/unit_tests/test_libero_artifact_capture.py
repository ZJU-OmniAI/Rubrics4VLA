import numpy as np
import pytest
from omegaconf import OmegaConf


try:
    from rlinf.envs.libero.libero_env import LiberoEnv
    from rlinf.envs.libero.venv import _render_env
except Exception as exc:  # pragma: no cover - depends on optional LIBERO install
    LiberoEnv = None
    _render_env = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


class _DummyRenderEnv:
    def __init__(self, rendered=None, should_raise=False):
        self.rendered = rendered
        self.should_raise = should_raise
        self.calls = []

    def render(self, **kwargs):
        self.calls.append(kwargs)
        if self.should_raise:
            raise RuntimeError("render failed")
        return self.rendered


def _raw_obs(value=10, h=4, w=4):
    return {
        "agentview_image": np.full((h, w, 3), value, dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([1, 0, 0, 0], dtype=np.float32),
        "robot0_gripper_qpos": np.zeros(2, dtype=np.float32),
    }


def _make_env(rendered=None, should_raise=False, native_required=False, num_envs=1):
    if LiberoEnv is None:
        pytest.skip(f"LIBERO unavailable: {IMPORT_ERROR}")
    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = num_envs
    env.env = _DummyRenderEnv(rendered=rendered, should_raise=should_raise)
    env.video_cfg = OmegaConf.create(
        {
            "fps": 3,
            "rubrics_capture": {
                "enabled": True,
                "fps": 3,
                "camera_name": "agentview",
                "camera_height": 8,
                "camera_width": 8,
                "native_resolution_required": native_required,
            },
        }
    )
    env.rubrics_capture = env.video_cfg.rubrics_capture
    return env


def test_libero_artifact_capture_prefers_rendered_native_frame():
    rendered = [np.full((8, 8, 3), 42, dtype=np.uint8)]
    env = _make_env(rendered=rendered)

    info = env._build_rubrics_artifact_info([_raw_obs()])

    assert env.env.calls == [
        {"camera_name": "agentview", "height": 8, "width": 8}
    ]
    assert np.asarray(info["artifact_frames"][0][0]).shape == (8, 8, 3)
    assert info["artifact_native_resolution"] == [True]
    assert info["artifact_frame_source"] == ["render"]
    assert info["artifact_resolution"] == [[8, 8]]


def test_libero_artifact_capture_resize_fallback_marks_non_native():
    env = _make_env(should_raise=True)

    info = env._build_rubrics_artifact_info([_raw_obs(value=7, h=4, w=4)])

    frame = np.asarray(info["artifact_frames"][0][0])
    assert frame.shape == (8, 8, 3)
    assert info["artifact_native_resolution"] == [False]
    assert info["artifact_frame_source"] == ["agentview_image_resize"]
    assert info["artifact_source_resolution"] == [[4, 4]]


def test_libero_artifact_capture_marks_render_resize_non_native():
    rendered = [np.full((4, 4, 3), 42, dtype=np.uint8)]
    env = _make_env(rendered=rendered)

    info = env._build_rubrics_artifact_info([_raw_obs()])

    frame = np.asarray(info["artifact_frames"][0][0])
    assert frame.shape == (8, 8, 3)
    assert info["artifact_native_resolution"] == [False]
    assert info["artifact_frame_source"] == ["render_resize"]
    assert info["artifact_source_resolution"] == [[4, 4]]


def test_libero_artifact_capture_native_required_rejects_fallback():
    env = _make_env(should_raise=True, native_required=True)

    with pytest.raises(RuntimeError, match="native target resolution"):
        env._build_rubrics_artifact_info([_raw_obs(h=4, w=4)])


def test_libero_artifact_capture_keeps_multi_env_alignment():
    rendered = [
        np.full((8, 8, 3), 11, dtype=np.uint8),
        np.full((8, 8, 3), 22, dtype=np.uint8),
    ]
    env = _make_env(rendered=rendered, num_envs=2)

    info = env._build_rubrics_artifact_info([_raw_obs(), _raw_obs()])

    assert len(info["artifact_frames"]) == 2
    assert np.asarray(info["artifact_frames"][0][0])[0, 0, 0] == 11
    assert np.asarray(info["artifact_frames"][1][0])[0, 0, 0] == 22
    assert info["artifact_native_resolution"] == [True, True]
    assert info["artifact_frame_source"] == ["render", "render"]


def test_libero_worker_render_uses_inner_env_when_wrapper_has_no_render():
    if _render_env is None:
        pytest.skip(f"LIBERO unavailable: {IMPORT_ERROR}")

    class _InnerEnv:
        def __init__(self):
            self.calls = []

        def render(self, **kwargs):
            self.calls.append(kwargs)
            return "frame"

    class _Wrapper:
        def __init__(self):
            self.env = _InnerEnv()

    wrapper = _Wrapper()

    assert _render_env(wrapper, {"camera_name": "agentview"}) == "frame"
    assert wrapper.env.calls == [{"camera_name": "agentview"}]


def test_libero_worker_render_uses_inner_sim_render_when_needed():
    if _render_env is None:
        pytest.skip(f"LIBERO unavailable: {IMPORT_ERROR}")

    class _Sim:
        def __init__(self):
            self.calls = []

        def render(self, **kwargs):
            self.calls.append(kwargs)
            return "sim-frame"

    class _InnerEnv:
        def __init__(self):
            self.sim = _Sim()

        def render(self, **kwargs):
            raise TypeError("render kwargs unsupported")

    class _Wrapper:
        def __init__(self):
            self.env = _InnerEnv()

    wrapper = _Wrapper()

    result = _render_env(
        wrapper,
        {"camera_name": "agentview", "height": 8, "width": 8},
    )

    assert result == "sim-frame"
    assert wrapper.env.sim.calls == [
        {"width": 8, "height": 8, "camera_name": "agentview"}
    ]
