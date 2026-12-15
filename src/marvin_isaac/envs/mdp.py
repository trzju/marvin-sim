"""Isaac Lab MDP observation, reward, termination, and reset helpers for Marvin Pro tasks."""

from __future__ import annotations

from typing import Any

from marvin_isaac.envs.scene_cfg import DEFAULT_TABLETOP_LAYOUT


def object_position_in_robot_root_frame(
    env: Any,
    robot_name: str = "robot",
    object_name: str = "target_cube",
) -> Any:
    """Return 3D position of `object_name` expressed in the robot root frame `(num_envs, 3)`."""
    import torch

    robot = env.scene[robot_name]
    obj = env.scene[object_name]
    obj_pos_w = obj.data.root_pos_w[:, :3]
    root_pos_w = robot.data.root_pos_w[:, :3]
    # Marvin_Pro has fixed upright base with identity yaw by default; subtract env origin / root_pos_w
    return (obj_pos_w - root_pos_w).to(dtype=torch.float32)


def camera_rgb_tensor(env: Any, sensor_name: str = "head_realsense") -> Any:
    """Return `(num_envs, H, W, 3)` uint8/float RGB image from an Isaac Lab Camera sensor."""
    sensor = env.scene.sensors[sensor_name]
    rgb = sensor.data.output["rgb"]
    return rgb[..., :3]


def camera_depth_tensor(env: Any, sensor_name: str = "head_realsense") -> Any:
    """Return `(num_envs, H, W, 1)` depth image (meters) from an Isaac Lab Camera sensor."""
    sensor = env.scene.sensors[sensor_name]
    depth = sensor.data.output["distance_to_image_plane"]
    if depth.ndim == 3:
        return depth.unsqueeze(-1)
    return depth


def object_is_lifted(
    env: Any,
    minimal_height: float = 0.86,
    object_name: str = "target_cube",
) -> Any:
    """Binary reward / predicate `(num_envs,)` indicating `object_name` is lifted above `minimal_height`."""
    import torch

    obj = env.scene[object_name]
    return torch.where(obj.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_reached_goal_zone(
    env: Any,
    goal_xy: tuple[float, float] = (DEFAULT_TABLETOP_LAYOUT.goal_zone_pos[0], DEFAULT_TABLETOP_LAYOUT.goal_zone_pos[1]),
    xy_threshold: float = 0.075,
    max_z: float = 0.83,
    min_z: float = 0.75,
    object_name: str = "target_cube",
) -> Any:
    """Predicate `(num_envs,)` bool tensor for successful placement in the goal zone."""
    import torch

    rel_pos = object_position_in_robot_root_frame(env, object_name=object_name)
    dx = rel_pos[:, 0] - goal_xy[0]
    dy = rel_pos[:, 1] - goal_xy[1]
    xy_dist = torch.sqrt(dx * dx + dy * dy)
    z_ok = (rel_pos[:, 2] >= min_z) & (rel_pos[:, 2] <= max_z)
    return (xy_dist <= xy_threshold) & z_ok


def object_dropped_below_table(
    env: Any,
    min_height: float = 0.55,
    object_name: str = "target_cube",
) -> Any:
    """Termination predicate `(num_envs,)` bool tensor when target falls off the table."""
    obj = env.scene[object_name]
    return obj.data.root_pos_w[:, 2] < min_height


def reaching_reward(
    env: Any,
    ee_body_name: str = "left_link7",
    object_name: str = "target_cube",
    std: float = 0.15,
) -> Any:
    """Smooth `1 - tanh(dist / std)` reaching reward between `ee_body_name` and `object_name`."""
    import torch

    robot = env.scene["robot"]
    obj = env.scene[object_name]
    body_idx = robot.find_bodies(ee_body_name)[0][0]
    ee_pos_w = robot.data.body_pos_w[:, body_idx, :3]
    obj_pos_w = obj.data.root_pos_w[:, :3]
    dist = torch.norm(ee_pos_w - obj_pos_w, dim=-1)
    return 1.0 - torch.tanh(dist / std)
