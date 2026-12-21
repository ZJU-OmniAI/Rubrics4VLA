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

import warnings
from multiprocessing import Pipe, connection
from multiprocessing.context import Process
from typing import Any, Callable, Optional, Union

import gymnasium as gym
import numpy as np

from rlinf.envs.venv import (
    BaseVectorEnv,
    CloudpickleWrapper,
    EnvWorker,
    ShArray,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _setup_buf,
)

gym_old_venv_step_type = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
warnings.simplefilter("once", DeprecationWarning)


def _metaworld_base_env(env: gym.Env) -> Any:
    return getattr(env, "unwrapped", env)


def _metaworld_attr(base: Any, names: tuple[str, ...]) -> Any:
    for name in names:
        try:
            value = getattr(base, name)
        except Exception:
            continue
        if value is not None:
            return value
    return None


def _metaworld_position(base: Any, names: tuple[str, ...]) -> Any:
    value = _metaworld_attr(base, names)
    if callable(value):
        try:
            value = value()
        except Exception:
            value = None
    if value is not None:
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        return value[:3].tolist() if value.size >= 3 else value.tolist()
    getter = getattr(base, "get_body_com", None)
    if getter is not None:
        for body_name in ("obj", "puck", "handle", "peg", "box", "basket"):
            try:
                value = getter(body_name)
            except Exception:
                continue
            if value is not None:
                value = np.asarray(value, dtype=np.float32).reshape(-1)
                return value[:3].tolist() if value.size >= 3 else value.tolist()
    return None


def _metaworld_body_name(model: Any, body_id: int) -> str:
    try:
        return str(model.body(int(body_id)).name or "")
    except Exception:
        return ""


def _metaworld_geom_name(model: Any, geom_id: int) -> str:
    try:
        return str(model.geom(int(geom_id)).name or "")
    except Exception:
        return ""


def _metaworld_is_robot_body(name: str) -> bool:
    name = name.lower()
    return any(
        token in name
        for token in (
            "robot",
            "sawyer",
            "right_",
            "arm",
            "wrist",
            "gripper",
            "hand",
            "claw",
            "pad",
        )
    )


def _metaworld_target_body_names(base: Any, target: Any) -> set[str]:
    """Find non-robot bodies geometrically attached to the active object."""
    if target is None:
        return set()
    model = getattr(base, "model", None)
    data = getattr(base, "data", None)
    geom_xpos = getattr(data, "geom_xpos", None) if data is not None else None
    geom_bodyid = getattr(model, "geom_bodyid", None) if model is not None else None
    if model is None or geom_xpos is None or geom_bodyid is None:
        return set()
    target = np.asarray(target, dtype=np.float32).reshape(-1)[:3]
    if target.size != 3:
        return set()
    distances: dict[str, float] = {}
    for geom_id in range(int(getattr(model, "ngeom", len(geom_xpos)))):
        try:
            position = np.asarray(geom_xpos[geom_id], dtype=np.float32).reshape(-1)[:3]
            body_id = int(geom_bodyid[geom_id])
            name = _metaworld_body_name(model, body_id)
        except Exception:
            continue
        if name and not _metaworld_is_robot_body(name):
            distance = float(np.linalg.norm(position - target))
            distances[name] = min(distance, distances.get(name, float("inf")))
    if not distances:
        return set()
    nearest = min(distances.values())
    # Include tied geoms from the same task object, but exclude nearby table
    # geometry whose center can be close to a low object.
    return {
        name
        for name, distance in distances.items()
        if distance <= nearest + 1e-5 and distance <= 0.15
    }


def _metaworld_allows_target_contact(base: Any) -> bool:
    """Reach tasks have no intended object contact; manipulation tasks do."""
    return "reach" not in type(base).__name__.lower()


def _metaworld_behavior_info(env: gym.Env) -> dict[str, Any]:
    """Expose standard behavior-diagnostics fields from one MetaWorld env."""
    base = _metaworld_base_env(env)
    info: dict[str, Any] = {}

    if bool(getattr(base, "enable_behavior_object_info", False)):
        target = _metaworld_position(
            base,
            ("obj_pos", "_obj_pos", "object_pos", "current_obj_pos", "_get_pos_objects"),
        )
        goal = _metaworld_position(
            base, ("_get_pos_goal", "_target_pos", "goal_pos", "goal")
        )
        gripper = _metaworld_position(
            base, ("tcp_center", "hand_pos", "gripper_center", "get_endeff_pos")
        )
        if target is not None:
            info["target_position"] = target
        if goal is not None:
            info["goal_position"] = goal
        if gripper is not None:
            info["gripper_position"] = gripper
    if bool(getattr(base, "enable_behavior_collision_info", False)):
        model = getattr(base, "model", None)
        data = getattr(base, "data", None)
        all_events = []
        violation_events = []
        target = _metaworld_position(
            base,
            ("obj_pos", "_obj_pos", "object_pos", "current_obj_pos", "_get_pos_objects"),
        )
        allowed_target_bodies = _metaworld_target_body_names(base, target)
        allows_target_contact = _metaworld_allows_target_contact(base)
        if model is not None and data is not None:
            for contact_id in range(int(getattr(data, "ncon", 0))):
                contact = data.contact[contact_id]
                geom1 = int(contact.geom1)
                geom2 = int(contact.geom2)
                body1 = _metaworld_body_name(model, int(model.geom_bodyid[geom1]))
                body2 = _metaworld_body_name(model, int(model.geom_bodyid[geom2]))
                robot1 = _metaworld_is_robot_body(body1)
                robot2 = _metaworld_is_robot_body(body2)
                if not (robot1 or robot2) or (robot1 and robot2):
                    continue
                event = {
                    "geom1": _metaworld_geom_name(model, geom1),
                    "geom2": _metaworld_geom_name(model, geom2),
                    "body1": body1,
                    "body2": body2,
                    "body1_id": int(model.geom_bodyid[geom1]),
                    "body2_id": int(model.geom_bodyid[geom2]),
                    "step": int(getattr(base, "_behavior_step", 0)),
                }
                all_events.append(event)
                non_robot_body = body2 if robot1 else body1
                allowed = allows_target_contact and non_robot_body in allowed_target_bodies
                event["allowed_contact"] = bool(allowed)
                if not allowed:
                    violation_events.append(event)
        info["collision_events"] = violation_events
        info["all_contact_events"] = all_events
        info["collision"] = bool(violation_events)
        info["collision_count"] = len(violation_events)
        info["contact_count"] = len(all_events)
        info["collision_control_steps"] = 1
    return info


def _augment_metaworld_step_return(env: gym.Env, env_return: Any) -> Any:
    if not isinstance(env_return, (tuple, list)) or len(env_return) < 5:
        return env_return
    extra = _metaworld_behavior_info(env)
    if not extra:
        return env_return
    info = env_return[4]
    merged = dict(info) if isinstance(info, dict) else {}
    merged.update(extra)
    stage_flags = {}
    if "grasp_success" in merged:
        stage_flags["grasp"] = float(bool(merged["grasp_success"]))
    if "in_place_reward" in merged:
        stage_flags["transport"] = float(float(merged["in_place_reward"]) >= 0.5)
    if "success" in merged:
        stage_flags["place"] = float(bool(merged["success"]))
    if stage_flags:
        merged["stage_flags"] = stage_flags
    return (*env_return[:4], merged)


def configure_metaworld_render(env: gym.Env, camera_pos=None) -> gym.Env:
    """Apply the fixed MetaWorld camera without assuming wrapper depth.

    MetaWorld 3.0 uses a different Gymnasium wrapper stack from older releases.
    Walking a fixed number of ``.env`` attributes can address a wrapper rather
    than the MuJoCo environment and can crash in native rendering code.
    ``unwrapped`` is the stable Gymnasium API for reaching the base environment.
    """
    base_env = getattr(env, "unwrapped", env)
    model = getattr(base_env, "model", None)
    if model is not None and camera_pos is not None:
        camera_pos = np.asarray(camera_pos, dtype=np.float64)
        cam_pos = getattr(model, "cam_pos", None)
        if camera_pos.shape == (3,) and cam_pos is not None:
            if cam_pos.ndim == 2 and cam_pos.shape[0] > 2 and cam_pos.shape[1] >= 3:
                cam_pos[2] = camera_pos
    return env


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
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                p.close()
                break
            if cmd == "step":
                env_return = env.step(data)
                base = _metaworld_base_env(env)
                if hasattr(base, "_behavior_step"):
                    base._behavior_step += 1
                env_return = _augment_metaworld_step_return(env, env_return)
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd == "reset":
                retval = env.reset(**data)
                base = _metaworld_base_env(env)
                if hasattr(base, "_behavior_step"):
                    base._behavior_step = 0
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
                p.send(env.render(**data) if hasattr(env, "render") else None)
            elif cmd == "seed":
                if hasattr(env, "seed"):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == "getattr":
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == "setattr":
                setattr(env.unwrapped, data["key"], data["value"])
            elif cmd == "reconfigure":
                # metaworld reconfigure
                base = _metaworld_base_env(env)
                behavior_flags = {
                    key: bool(getattr(base, key, False))
                    for key in (
                        "enable_behavior_object_info",
                        "enable_behavior_collision_info",
                    )
                }
                env.close()
                env_name = data.pop("env_name")
                env = gym.make(
                    "Meta-World/MT1",
                    env_name=env_name,
                    render_mode="rgb_array",
                    camera_id=2,
                    disable_env_checker=True,
                )
                # Set camera position to align with SFT.  Wrapper depth changed
                # in MetaWorld 3.0/Gymnasium 1.3, so use ``unwrapped``.
                configure_metaworld_render(
                    env, camera_pos=[0.75, 0.075, 0.7]
                )
                new_base = _metaworld_base_env(env)
                for key, value in behavior_flags.items():
                    setattr(new_base, key, value)
                new_base._behavior_step = 0
                p.send(None)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()


class ReconfigureSubprocEnvWorker(SubprocEnvWorker):
    def __init__(self, env_fn: Callable[[], gym.Env], share_memory: bool = False):
        self.parent_remote, self.child_remote = Pipe()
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
        self.process = Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        EnvWorker.__init__(self, env_fn)

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(["reconfigure", env_fn_param])
        return self.parent_remote.recv()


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
