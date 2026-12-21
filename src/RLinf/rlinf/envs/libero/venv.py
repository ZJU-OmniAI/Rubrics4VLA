# Modified for Rubrics4VLA; derived from RLinf. See UPSTREAM.md.
# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import gc
import ctypes
import logging
import multiprocessing
import os
import warnings
from multiprocessing import connection
from typing import Any, Callable, Optional, Union

import gym
import numpy as np

from rlinf.envs.libero.privileged_reward import extract_goal_distance
from rlinf.envs.libero.utils import get_libero_type, prefer_local_libero_source
from rlinf.envs.venv import (
    BaseVectorEnv,
    CloudpickleWrapper,
    EnvWorker,
    ShArray,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _setup_buf,
)


prefer_local_libero_source()

gym_old_venv_step_type = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
warnings.simplefilter("once", DeprecationWarning)
logger = logging.getLogger(__name__)


def _missing_offscreen_render_env(*args, **kwargs):
    del args, kwargs
    raise ImportError(
        "Could not import OffScreenRenderEnv from libero, liberopro, or liberoplus."
    )


def _import_offscreen_render_env():
    # Dynamic Module Import Logic for Libero Pro / Plus
    libero_type = get_libero_type()
    if libero_type == "pro":
        try:
            from liberopro.liberopro.envs import OffScreenRenderEnv as env_cls

            return env_cls
        except ImportError as exc:
            logger.warning(
                "[Venv] LIBERO_TYPE=pro import failed (%s); falling back to standard libero",
                exc,
            )
            from libero.libero.envs import OffScreenRenderEnv as env_cls

            return env_cls

    if libero_type == "plus":
        try:
            from liberoplus.liberoplus.envs import OffScreenRenderEnv as env_cls

            return env_cls
        except ImportError as exc:
            logger.warning(
                "[Venv] LIBERO_TYPE=plus import failed (%s); falling back to standard libero",
                exc,
            )
            from libero.libero.envs import OffScreenRenderEnv as env_cls

            return env_cls

    for module_name in (
        "libero.libero.envs",
        "liberopro.liberopro.envs",
        "liberoplus.liberoplus.envs",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        return module.OffScreenRenderEnv
    return _missing_offscreen_render_env


OffScreenRenderEnv = _import_offscreen_render_env()
if OffScreenRenderEnv is not _missing_offscreen_render_env:
    _offscreen_module = importlib.import_module(OffScreenRenderEnv.__module__)
    logger.warning(
        "[Libero Import] OffScreenRenderEnv module=%s file=%s",
        OffScreenRenderEnv.__module__,
        getattr(_offscreen_module, "__file__", "unknown"),
    )


def _trim_worker_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _render_env(target_env, data):
    render_kwargs = dict(data or {})
    candidates = [target_env]

    inner_env = getattr(target_env, "env", None)
    if inner_env is not None:
        candidates.append(inner_env)

    for candidate in candidates:
        render_fn = getattr(candidate, "render", None)
        if not callable(render_fn):
            continue
        try:
            return render_fn(**render_kwargs)
        except TypeError as exc:
            logger.debug("[Libero render] render kwargs unsupported: %s", exc)

    for candidate in candidates:
        sim = getattr(candidate, "sim", None)
        sim_render = getattr(sim, "render", None)
        if not callable(sim_render):
            continue

        width = render_kwargs.get("width")
        height = render_kwargs.get("height")
        camera_name = render_kwargs.get("camera_name")
        if width is None or height is None:
            continue
        return sim_render(
            width=int(width),
            height=int(height),
            camera_name=camera_name,
        )
    return None


def _iter_libero_env_chain(target_env):
    pending = [target_env]
    seen = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("env", "unwrapped"):
            child = getattr(current, attr, None)
            if child is not None and child is not current:
                pending.append(child)


def _get_libero_env_attr(target_env, name, default=None):
    for current in _iter_libero_env_chain(target_env):
        if hasattr(current, name):
            return getattr(current, name)
    return default


def _set_libero_env_attr(target_env, name, value):
    updated = False
    for current in _iter_libero_env_chain(target_env):
        try:
            setattr(current, name, value)
            updated = True
        except Exception:
            logger.debug("[Libero env attr] failed to set %s on %r", name, current)
    return updated


def _libero_behavior_debug_state(target_env, obs=None):
    env = _find_libero_inner_env(target_env)
    parsed_problem = getattr(env, "parsed_problem", None)
    goal_state = None
    if isinstance(parsed_problem, dict):
        goal_state = parsed_problem.get("goal_state")
    obs_keys = sorted(obs.keys())[:12] if isinstance(obs, dict) else []
    return {
        "inner_env": type(env).__name__ if env is not None else None,
        "parsed_problem": isinstance(parsed_problem, dict),
        "goal_state": goal_state,
        "objects": list((getattr(env, "objects_dict", {}) or {}).keys())[:8]
        if env is not None
        else [],
        "object_states": list((getattr(env, "object_states_dict", {}) or {}).keys())[:8]
        if env is not None
        else [],
        "obj_body_id": list((getattr(env, "obj_body_id", {}) or {}).keys())[:8]
        if env is not None
        else [],
        "obs_type": type(obs).__name__,
        "obs_keys": obs_keys,
    }


def _position_from_libero_env(target_env, name):
    env = _find_libero_inner_env(target_env)
    if env is None or name is None:
        return None

    try:
        object_states = getattr(env, "object_states_dict", {}) or {}
        state = object_states.get(name)
        if state is not None and hasattr(state, "get_geom_state"):
            geom_state = state.get_geom_state()
            if isinstance(geom_state, dict) and geom_state.get("pos") is not None:
                return np.asarray(geom_state["pos"], dtype=np.float64).copy()
    except Exception:
        pass

    try:
        obj_body_id = getattr(env, "obj_body_id", {}) or {}
        if name in obj_body_id:
            return np.asarray(env.sim.data.body_xpos[obj_body_id[name]], dtype=np.float64).copy()
    except Exception:
        pass

    try:
        object_sites = getattr(env, "object_sites_dict", {}) or {}
        if name in object_sites:
            return np.asarray(env.sim.data.get_site_xpos(name), dtype=np.float64).copy()
    except Exception:
        pass

    return None


def _find_libero_inner_env(target_env):
    attrs = ("parsed_problem", "object_states_dict", "objects_dict", "obj_body_id")
    for current in _iter_libero_env_chain(target_env):
        if any(hasattr(current, attr) for attr in attrs):
            return current
    return None


def _extract_libero_behavior_object_info(target_env, obs):
    env = _find_libero_inner_env(target_env)
    parsed_problem = getattr(env, "parsed_problem", None)
    if not isinstance(parsed_problem, dict):
        return {}

    goal_state = parsed_problem.get("goal_state") or []
    if not goal_state:
        return {}

    target_name = None
    goal_name = None
    source = None
    for state in goal_state:
        if not isinstance(state, (list, tuple)) or len(state) < 2:
            continue
        predicate = str(state[0]).lower()
        if len(state) >= 3 and predicate in {"on", "in"}:
            target_name = state[1]
            goal_name = state[2]
            source = predicate
            break

    if target_name is None:
        for state in goal_state:
            if not isinstance(state, (list, tuple)) or len(state) < 2:
                continue
            target_name = state[1]
            source = str(state[0]).lower()
            break

    if target_name is None:
        return {}

    target_position = None
    goal_position = None
    gripper_position = None
    if isinstance(obs, dict):
        target_obs = obs.get(f"{target_name}_pos")
        goal_obs = obs.get(f"{goal_name}_pos") if goal_name is not None else None
        gripper_obs = obs.get("robot0_eef_pos")
        if target_obs is not None:
            target_position = np.asarray(target_obs, dtype=np.float64).copy()
        if goal_obs is not None:
            goal_position = np.asarray(goal_obs, dtype=np.float64).copy()
        if gripper_obs is not None:
            gripper_position = np.asarray(gripper_obs, dtype=np.float64).copy()

    if target_position is None:
        target_position = _position_from_libero_env(target_env, target_name)
    if goal_name is not None and goal_position is None:
        goal_position = _position_from_libero_env(target_env, goal_name)
    if target_position is None:
        return {}

    distractors = []
    try:
        objects_dict = getattr(env, "objects_dict", {}) or {}
        for object_name in objects_dict.keys():
            if object_name in {target_name, goal_name}:
                continue
            position = None
            if isinstance(obs, dict) and obs.get(f"{object_name}_pos") is not None:
                position = np.asarray(obs[f"{object_name}_pos"], dtype=np.float64).copy()
            if position is None:
                position = _position_from_libero_env(target_env, object_name)
            if position is not None:
                distractors.append(position)
    except Exception:
        distractors = []

    trace = {
        "target_position": target_position,
        "behavior_object_source": source,
    }
    if goal_position is not None:
        trace["goal_position"] = goal_position
    if gripper_position is not None:
        trace["gripper_position"] = gripper_position
    if distractors:
        trace["distractor_positions"] = np.stack(distractors, axis=0)
    return trace


def _worker(
    parent: connection.Connection,
    p: connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
    obs_bufs: Optional[Union[dict, tuple, ShArray]] = None,
) -> None:
    def _encode_obs(
        obs: Union[dict, tuple, np.ndarray], buffer: Union[dict, tuple, ShArray]
    ) -> None:
        if isinstance(obs, np.ndarray) and isinstance(buffer, ShArray):
            buffer.save(obs)
        elif isinstance(obs, tuple) and isinstance(buffer, tuple):
            for o, b in zip(obs, buffer):
                _encode_obs(o, b)
        elif isinstance(obs, dict) and isinstance(buffer, dict):
            for k in obs.keys():
                _encode_obs(obs[k], buffer[k])
        return None

    parent.close()
    env = env_fn_wrapper.data()
    behavior_debug_logged = {
        "enabled": False,
        "success": False,
        "empty": False,
        "exception": False,
        "setattr": False,
        "reconfigure": False,
    }
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                p.close()
                break
            if cmd == "step":
                env_return = env.step(data)
                if _get_libero_env_attr(env, "privileged_reward_mode") == "distance":
                    env_return[-1].update(
                        extract_goal_distance(
                            _find_libero_inner_env(env),
                            _extract_libero_behavior_object_info(env, env_return[0]),
                        )
                    )
                behavior_object_info_enabled = bool(
                    _get_libero_env_attr(
                        env,
                        "enable_behavior_object_info",
                        False,
                    )
                )
                if behavior_object_info_enabled:
                    if not behavior_debug_logged["enabled"]:
                        logger.warning(
                            "[Libero behavior object] enabled in subprocess; state=%s",
                            _libero_behavior_debug_state(env, env_return[0]),
                        )
                        behavior_debug_logged["enabled"] = True
                    try:
                        behavior_object_info = _extract_libero_behavior_object_info(
                            env, env_return[0]
                        )
                        if behavior_object_info and isinstance(env_return[-1], dict):
                            env_return[-1].update(behavior_object_info)
                            if not behavior_debug_logged["success"]:
                                logger.warning(
                                    "[Libero behavior object] extracted keys=%s",
                                    sorted(behavior_object_info.keys()),
                                )
                                behavior_debug_logged["success"] = True
                        elif not behavior_debug_logged["empty"]:
                            logger.warning(
                                "[Libero behavior object] extraction returned empty; state=%s",
                                _libero_behavior_debug_state(env, env_return[0]),
                            )
                            behavior_debug_logged["empty"] = True
                    except Exception as exc:
                        if not behavior_debug_logged["exception"]:
                            logger.warning(
                                "[Libero behavior object] extraction failed: %s; state=%s",
                                exc,
                                _libero_behavior_debug_state(env, env_return[0]),
                            )
                            behavior_debug_logged["exception"] = True
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd == "reset":
                retval = env.reset(**data)
                reset_returns_info = (
                    isinstance(retval, (tuple, list))
                    and len(retval) == 2
                    and isinstance(retval[1], dict)
                )
                if reset_returns_info:
                    obs, info = retval
                else:
                    obs = retval
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                if reset_returns_info:
                    p.send((obs, info))
                else:
                    p.send(obs)
            elif cmd == "close":
                p.send(env.close())
                p.close()
                break
            elif cmd == "render":
                try:
                    rendered = _render_env(env, data)
                    p.send(rendered)
                    del rendered
                    _trim_worker_memory()
                except Exception as exc:
                    logger.debug("[Libero render] artifact render failed: %s", exc)
                    p.send(None)
            elif cmd == "seed":
                if hasattr(env, "seed"):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == "getattr":
                p.send(_get_libero_env_attr(env, data))
            elif cmd == "setattr":
                updated = _set_libero_env_attr(env, data["key"], data["value"])
                if (
                    data["key"] == "enable_behavior_object_info"
                    and not behavior_debug_logged["setattr"]
                ):
                    logger.warning(
                        "[Libero behavior object] setattr %s=%s updated=%s effective=%s",
                        data["key"],
                        data["value"],
                        updated,
                        _get_libero_env_attr(env, data["key"], None),
                    )
                    behavior_debug_logged["setattr"] = True
            elif cmd == "check_success":
                p.send(env.check_success())
            elif cmd == "get_segmentation_of_interest":
                p.send(env.get_segmentation_of_interest(data))
            elif cmd == "get_sim_state":
                p.send(env.get_sim_state())
            elif cmd == "set_init_state":
                obs = env.set_init_state(data)
                p.send(obs)
            elif cmd == "reconfigure":
                behavior_object_info_enabled = _get_libero_env_attr(
                    env,
                    "enable_behavior_object_info",
                    None,
                )
                env.close()
                seed = data.pop("seed")
                env = OffScreenRenderEnv(**data)
                env.seed(seed)
                if behavior_object_info_enabled is not None:
                    updated = _set_libero_env_attr(
                        env,
                        "enable_behavior_object_info",
                        bool(behavior_object_info_enabled),
                    )
                    if not behavior_debug_logged["reconfigure"]:
                        logger.warning(
                            "[Libero behavior object] reconfigure preserved enabled=%s updated=%s effective=%s",
                            bool(behavior_object_info_enabled),
                            updated,
                            _get_libero_env_attr(
                                env,
                                "enable_behavior_object_info",
                                None,
                            ),
                        )
                        behavior_debug_logged["reconfigure"] = True
                p.send(None)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()


class ReconfigureSubprocEnvWorker(SubprocEnvWorker):
    def __init__(self, env_fn: Callable[[], gym.Env], share_memory: bool = False):
        self._persistent_env_attrs = {}
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            dummy = env_fn()
            obs_space = dummy.observation_space
            dummy.close()
            del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
        )
        self.process = ctx.Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        EnvWorker.__init__(self, env_fn)

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(["reconfigure", env_fn_param])
        result = self.parent_remote.recv()
        for key, value in self._persistent_env_attrs.items():
            self.set_env_attr(key, value)
        return result

    def set_env_attr(self, key: str, value: Any) -> None:
        self._persistent_env_attrs[key] = value
        super().set_env_attr(key, value)


class ReconfigureSubprocEnv(SubprocVectorEnv):
    def __init__(self, env_fns: list[Callable[[], gym.Env]], **kwargs: Any) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> ReconfigureSubprocEnvWorker:
            return ReconfigureSubprocEnvWorker(fn, share_memory=False)

        BaseVectorEnv.__init__(self, env_fns, worker_fn, **kwargs)

    def reconfigure_env_fns(self, env_fns, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)

        for j, i in enumerate(id):
            self.workers[i].reconfigure_env_fn(env_fns[j])
