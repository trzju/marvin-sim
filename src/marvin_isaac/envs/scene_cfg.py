"""InteractiveSceneCfg and tabletop workspace layout for Marvin Pro bimanual tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from marvin_isaac._isaaclab_compat import import_isaaclab_submodule
from marvin_isaac.robots import MARVIN_PRO_M6_SPEC, MarvinProRobotSpec, build_marvin_pro_articulation_cfg


@dataclass(frozen=True)
class TabletopTaskLayout:
    """Metric layout of the bimanual manipulation tabletop in `Marvin_Pro` base frame."""

    table_pos: tuple[float, float, float] = (0.52, 0.0, 0.74)
    table_size: tuple[float, float, float] = (0.70, 1.10, 0.04)

    # Top surface of table is z = 0.74 + 0.02 = 0.76 m
    table_surface_z: float = 0.76
    cube_size: tuple[float, float, float] = (0.048, 0.048, 0.048)
    cube_init_pos: tuple[float, float, float] = (0.48, 0.16, 0.785)
    secondary_obj_init_pos: tuple[float, float, float] = (0.50, -0.05, 0.795)
    goal_zone_pos: tuple[float, float, float] = (0.48, -0.22, 0.766)
    goal_zone_size: tuple[float, float, float] = (0.16, 0.16, 0.012)
    handover_waypoint_pos: tuple[float, float, float] = (0.46, 0.0, 0.94)

    camera_width: int = 640
    camera_height: int = 480


DEFAULT_TABLETOP_LAYOUT = TabletopTaskLayout()


def build_marvin_tabletop_scene_cfg(
    robot_spec: MarvinProRobotSpec = MARVIN_PRO_M6_SPEC,
    layout: TabletopTaskLayout = DEFAULT_TABLETOP_LAYOUT,
    assets_dir: Path | str | None = None,
    num_envs: int = 1,
    env_spacing: float = 2.2,
    enable_cameras: bool = True,
    enable_stereo_cameras: bool = False,
) -> Any:
    """Build an Isaac Lab `InteractiveSceneCfg` for Marvin Pro bimanual manipulation."""
    sim_utils = import_isaaclab_submodule("sim")
    assets_mod = import_isaaclab_submodule("assets")
    scene_mod = import_isaaclab_submodule("scene")
    sensors_mod = import_isaaclab_submodule("sensors")
    utils_mod = import_isaaclab_submodule("utils")

    AssetBaseCfg = assets_mod.AssetBaseCfg
    RigidObjectCfg = assets_mod.RigidObjectCfg
    InteractiveSceneCfg = scene_mod.InteractiveSceneCfg
    CameraCfg = sensors_mod.CameraCfg
    configclass = utils_mod.configclass

    attrs: dict[str, Any] = {
        "ground": AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.GroundPlaneCfg(),
        ),
        "dome_light": AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(intensity=2200.0, color=(0.85, 0.88, 0.92)),
        ),
        "robot": build_marvin_pro_articulation_cfg(
            spec=robot_spec,
            assets_dir=assets_dir,
            prim_path="{ENV_REGEX_NS}/Robot",
        ),
        "table": AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            init_state=AssetBaseCfg.InitialStateCfg(pos=layout.table_pos),
            spawn=sim_utils.CuboidCfg(
                size=layout.table_size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.30, 0.33), roughness=0.6),
            ),
        ),
        "goal_zone": AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/GoalZone",
            init_state=AssetBaseCfg.InitialStateCfg(pos=layout.goal_zone_pos),
            spawn=sim_utils.CuboidCfg(
                size=layout.goal_zone_size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.65, 0.28), roughness=0.4),
            ),
        ),
        "target_cube": RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/TargetCube",
            init_state=RigidObjectCfg.InitialStateCfg(pos=layout.cube_init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
            spawn=sim_utils.CuboidCfg(
                size=layout.cube_size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.12),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.2,
                    dynamic_friction=1.0,
                    restitution=0.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.86, 0.18, 0.16), roughness=0.35),
            ),
        ),
        "secondary_cylinder": RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/SecondaryCylinder",
            init_state=RigidObjectCfg.InitialStateCfg(pos=layout.secondary_obj_init_pos, rot=(1.0, 0.0, 0.0, 0.0)),
            spawn=sim_utils.CylinderCfg(
                radius=0.022,
                height=0.070,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.10),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.2,
                    dynamic_friction=1.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.42, 0.85), roughness=0.35),
            ),
        ),
    }

    if enable_cameras:
        # Attach to the authored Camera prim inside Marvin_Pro/payloads/Sensor/sensors.usda (`spawn=None`)
        attrs["head_realsense"] = CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{robot_spec.head_realsense_camera_rel_path}",
            update_period=0.04,
            height=layout.camera_height,
            width=layout.camera_width,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=None,
        )
        if enable_stereo_cameras:
            attrs["head_left_camera"] = CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{robot_spec.head_left_camera_rel_path}",
                update_period=0.04,
                height=layout.camera_height,
                width=layout.camera_width,
                data_types=["rgb"],
                spawn=None,
            )
            attrs["head_right_camera"] = CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{robot_spec.head_right_camera_rel_path}",
                update_period=0.04,
                height=layout.camera_height,
                width=layout.camera_width,
                data_types=["rgb"],
                spawn=None,
            )

    DynamicSceneCfg = configclass(type("MarvinTabletopSceneCfg", (InteractiveSceneCfg,), attrs))
    return DynamicSceneCfg(num_envs=num_envs, env_spacing=env_spacing)
