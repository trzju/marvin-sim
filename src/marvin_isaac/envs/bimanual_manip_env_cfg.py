"""Isaac Lab ManagerBasedRLEnvCfg builders and Gymnasium registry for Marvin Pro bimanual tasks.

Supports:
- `grasp`: Single/dual-arm tabletop object grasping and lifting
- `place`: Pick-and-place into the tabletop target zone
- `handover`: Left-arm pick -> midline handover -> right-arm placement
- Control modes: `"ik_rel"` (14D Differential IK + 2 grippers, ideal for VLA/RUA) and `"joint_pos"` (16D)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from marvin_isaac._isaaclab_compat import HAS_ISAACLAB, import_isaaclab_submodule
from marvin_isaac.envs import mdp as custom_mdp
from marvin_isaac.envs.scene_cfg import DEFAULT_TABLETOP_LAYOUT, TabletopTaskLayout, build_marvin_tabletop_scene_cfg
from marvin_isaac.robots import (
    LEFT_ARM_JOINT_NAMES,
    MARVIN_PRO_M6_SPEC,
    MARVIN_PRO_M6S_LITE_SPEC,
    RIGHT_ARM_JOINT_NAMES,
    ArmModelVariant,
    MarvinProRobotSpec,
)

TaskType = Literal["grasp", "place", "handover"]
ControlMode = Literal["ik_rel", "joint_pos"]


@dataclass(frozen=True)
class MarvinTaskSpec:
    """Pure-Python metadata for each registered Marvin Pro Isaac Lab task."""

    gym_id: str
    task_type: TaskType
    control_mode: ControlMode
    action_dim: int
    default_instruction: str


REGISTERED_TASK_SPECS: dict[str, MarvinTaskSpec] = {
    "Isaac-MarvinPro-Grasp-Direct-v0": MarvinTaskSpec(
        gym_id="Isaac-MarvinPro-Grasp-Direct-v0",
        task_type="grasp",
        control_mode="joint_pos",
        action_dim=16,
        default_instruction="Grasp the red cube on the table and lift it up.",
    ),
    "Isaac-MarvinPro-Grasp-IK-Rel-v0": MarvinTaskSpec(
        gym_id="Isaac-MarvinPro-Grasp-IK-Rel-v0",
        task_type="grasp",
        control_mode="ik_rel",
        action_dim=14,
        default_instruction="Grasp the red cube on the table and lift it up.",
    ),
    "Isaac-MarvinPro-Place-IK-Rel-v0": MarvinTaskSpec(
        gym_id="Isaac-MarvinPro-Place-IK-Rel-v0",
        task_type="place",
        control_mode="ik_rel",
        action_dim=14,
        default_instruction="Pick up the red cube and place it into the green goal tray.",
    ),
    "Isaac-MarvinPro-Handover-IK-Rel-v0": MarvinTaskSpec(
        gym_id="Isaac-MarvinPro-Handover-IK-Rel-v0",
        task_type="handover",
        control_mode="ik_rel",
        action_dim=14,
        default_instruction="Pick up the red cube with the left arm, hand it over to the right arm, and place it in the green tray.",
    ),
}


def build_marvin_env_cfg(
    task_type: TaskType = "grasp",
    control_mode: ControlMode = "ik_rel",
    arm_variant: ArmModelVariant = "M6_CCS",
    num_envs: int = 1,
    enable_cameras: bool = True,
    enable_stereo_cameras: bool = False,
    assets_dir: Path | str | None = None,
    layout: TabletopTaskLayout = DEFAULT_TABLETOP_LAYOUT,
) -> Any:
    """Construct a live Isaac Lab `ManagerBasedRLEnvCfg` for Marvin Pro."""
    envs_mod = import_isaaclab_submodule("envs")
    env_mdp = import_isaaclab_submodule("envs.mdp")
    managers_mod = import_isaaclab_submodule("managers")
    controllers_mod = import_isaaclab_submodule("controllers")
    utils_mod = import_isaaclab_submodule("utils")

    ManagerBasedRLEnvCfg = envs_mod.ManagerBasedRLEnvCfg
    EventTerm = managers_mod.EventTermCfg
    ObsGroup = managers_mod.ObservationGroupCfg
    ObsTerm = managers_mod.ObservationTermCfg
    RewTerm = managers_mod.RewardTermCfg
    DoneTerm = managers_mod.TerminationTermCfg
    SceneEntityCfg = managers_mod.SceneEntityCfg
    DifferentialIKControllerCfg = controllers_mod.DifferentialIKControllerCfg
    configclass = utils_mod.configclass

    robot_spec: MarvinProRobotSpec = (
        MARVIN_PRO_M6_SPEC if arm_variant == "M6_CCS" else MARVIN_PRO_M6S_LITE_SPEC
    )

    scene_cfg = build_marvin_tabletop_scene_cfg(
        robot_spec=robot_spec,
        layout=layout,
        assets_dir=assets_dir,
        num_envs=num_envs,
        enable_cameras=enable_cameras,
        enable_stereo_cameras=enable_stereo_cameras,
    )

    # Actions: either 14D Differential IK (6D left + 1D left_grip + 6D right + 1D right_grip)
    # or 16D direct JointPositionActionCfg (7D left + 1D left_grip + 7D right + 1D right_grip)
    if control_mode == "ik_rel":
        DiffIKActionCfg = env_mdp.DifferentialInverseKinematicsActionCfg
        left_arm_action = DiffIKActionCfg(
            asset_name="robot",
            joint_names=list(LEFT_ARM_JOINT_NAMES),
            body_name=robot_spec.left_ee_body_name(),
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DiffIKActionCfg.OffsetCfg(pos=(0.0, -0.095, 0.150)),
        )
        right_arm_action = DiffIKActionCfg(
            asset_name="robot",
            joint_names=list(RIGHT_ARM_JOINT_NAMES),
            body_name=robot_spec.right_ee_body_name(),
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
            ),
            scale=1.0,
            body_offset=DiffIKActionCfg.OffsetCfg(pos=(0.0, -0.095, 0.150)),
        )
    else:
        left_arm_action = env_mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=list(LEFT_ARM_JOINT_NAMES),
            scale=1.0,
            use_default_offset=False,
        )
        right_arm_action = env_mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=list(RIGHT_ARM_JOINT_NAMES),
            scale=1.0,
            use_default_offset=False,
        )

    left_gripper_action = env_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["left_gripper_joint"],
        open_command_expr={"left_gripper_joint": robot_spec.gripper_open_m},
        close_command_expr={"left_gripper_joint": robot_spec.gripper_closed_m},
    )
    right_gripper_action = env_mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["right_gripper_joint"],
        open_command_expr={"right_gripper_joint": robot_spec.gripper_open_m},
        close_command_expr={"right_gripper_joint": robot_spec.gripper_closed_m},
    )

    ActionsCfg = configclass(
        type(
            "MarvinActionsCfg",
            (),
            {
                "left_arm": left_arm_action,
                "left_gripper": left_gripper_action,
                "right_arm": right_arm_action,
                "right_gripper": right_gripper_action,
            },
        )
    )

    # Observations: `policy` proprioception/state group + optional `rgb_camera` group for VLA/RUA
    PolicyObsCfg = configclass(
        type(
            "MarvinPolicyObsCfg",
            (ObsGroup,),
            {
                "joint_pos": ObsTerm(func=env_mdp.joint_pos_rel),
                "joint_vel": ObsTerm(func=env_mdp.joint_vel_rel),
                "target_cube_pos": ObsTerm(
                    func=custom_mdp.object_position_in_robot_root_frame,
                    params={"object_name": "target_cube"},
                ),
                "actions": ObsTerm(func=env_mdp.last_action),
                "__post_init__": lambda self: setattr(self, "concatenate_terms", True),
            },
        )
    )

    obs_groups: dict[str, Any] = {"policy": PolicyObsCfg()}
    if enable_cameras:
        cam_terms: dict[str, Any] = {
            "head_rgb": ObsTerm(func=custom_mdp.camera_rgb_tensor, params={"sensor_name": "head_realsense"}),
            "head_depth": ObsTerm(func=custom_mdp.camera_depth_tensor, params={"sensor_name": "head_realsense"}),
            "__post_init__": lambda self: setattr(self, "concatenate_terms", False),
        }
        if enable_stereo_cameras:
            cam_terms["head_left_rgb"] = ObsTerm(
                func=custom_mdp.camera_rgb_tensor, params={"sensor_name": "head_left_camera"}
            )
            cam_terms["head_right_rgb"] = ObsTerm(
                func=custom_mdp.camera_rgb_tensor, params={"sensor_name": "head_right_camera"}
            )
        VisionObsCfg = configclass(type("MarvinVisionObsCfg", (ObsGroup,), cam_terms))
        obs_groups["vision"] = VisionObsCfg()

    ObservationsCfg = configclass(type("MarvinObservationsCfg", (), obs_groups))

    # Events: randomized tabletop object reset within arm workspace
    y_spawn_range = (0.10, 0.24) if task_type == "handover" else (-0.12, 0.22)
    EventsCfg = configclass(
        type(
            "MarvinEventsCfg",
            (),
            {
                "reset_all": EventTerm(func=env_mdp.reset_scene_to_default, mode="reset"),
                "reset_target_cube": EventTerm(
                    func=env_mdp.reset_root_state_uniform,
                    mode="reset",
                    params={
                        "pose_range": {"x": (-0.06, 0.06), "y": y_spawn_range, "z": (0.0, 0.0)},
                        "velocity_range": {},
                        "asset_cfg": SceneEntityCfg("target_cube"),
                    },
                ),
            },
        )
    )

    # Rewards tailored per task
    rew_terms: dict[str, Any] = {
        "reach_left": RewTerm(
            func=custom_mdp.reaching_reward,
            weight=1.0,
            params={"ee_body_name": "left_link7", "object_name": "target_cube"},
        ),
        "lift_cube": RewTerm(
            func=custom_mdp.object_is_lifted,
            weight=4.0,
            params={"minimal_height": 0.85, "object_name": "target_cube"},
        ),
        "action_rate": RewTerm(func=env_mdp.action_rate_l2, weight=-1e-3),
    }
    if task_type in ("place", "handover"):
        rew_terms["goal_bonus"] = RewTerm(
            func=lambda env: custom_mdp.object_reached_goal_zone(env).float(),
            weight=10.0,
        )
    if task_type == "handover":
        rew_terms["reach_right"] = RewTerm(
            func=custom_mdp.reaching_reward,
            weight=0.8,
            params={"ee_body_name": "right_link7", "object_name": "target_cube"},
        )
    RewardsCfg = configclass(type("MarvinRewardsCfg", (), rew_terms))

    # Terminations
    term_terms: dict[str, Any] = {
        "time_out": DoneTerm(func=env_mdp.time_out, time_out=True),
        "object_dropped": DoneTerm(func=custom_mdp.object_dropped_below_table),
    }
    if task_type in ("place", "handover"):
        term_terms["task_success"] = DoneTerm(func=custom_mdp.object_reached_goal_zone)
    TerminationsCfg = configclass(type("MarvinTerminationsCfg", (), term_terms))

    EnvCfgCls = configclass(
        type(
            "MarvinBimanualEnvCfg",
            (ManagerBasedRLEnvCfg,),
            {
                "scene": scene_cfg,
                "observations": ObservationsCfg(),
                "actions": ActionsCfg(),
                "events": EventsCfg(),
                "rewards": RewardsCfg(),
                "terminations": TerminationsCfg(),
            },
        )
    )

    cfg = EnvCfgCls()
    cfg.decimation = 4
    cfg.episode_length_s = 20.0 if task_type != "handover" else 30.0
    cfg.sim.dt = 0.01  # 100 Hz PhysX -> 25 Hz policy control rate (matches Open-RUA & VLA 25 Hz)
    cfg.sim.render_interval = cfg.decimation
    cfg.viewer.eye = (1.35, 0.85, 1.45)
    cfg.viewer.lookat = (0.45, 0.0, 0.85)
    return cfg


def register_marvin_isaac_tasks() -> list[str]:
    """Register Marvin Pro tasks with `gymnasium` when running inside an Isaac Lab environment."""
    import gymnasium as gym

    registered: list[str] = []
    for gym_id, spec in REGISTERED_TASK_SPECS.items():
        if gym_id in gym.registry:
            registered.append(gym_id)
            continue
        if not HAS_ISAACLAB:
            continue
        envs_mod = import_isaaclab_submodule("envs")

        def _make_cfg(s: MarvinTaskSpec = spec):
            return build_marvin_env_cfg(task_type=s.task_type, control_mode=s.control_mode)

        gym.register(
            id=gym_id,
            entry_point=f"{envs_mod.__name__}:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": _make_cfg},
        )
        registered.append(gym_id)
    return registered
