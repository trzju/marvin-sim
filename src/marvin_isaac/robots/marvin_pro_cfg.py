"""Isaac Lab ArticulationCfg & Robot Metadata for Tianji Marvin Pro Dual-Arm Platform.

Matches `fiveages-sim/robot_usds/manipulators/Tianji/Marvin_Pro/Marvin_Pro.usda`:
- Dual 7-DOF arms: `M6_CCS` or `M6S_Lite_CCS` (`left_joint1..7`, `right_joint1..7`)
- Dual parallel grippers: `Marvin_Gripper` (`left_gripper_joint`, `right_gripper_joint`, mimic follower)
- Head cameras: `head_realsense` (RGB-D D435), `head_left_camera`, `head_right_camera` (SHW5G stereo)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from marvin_isaac._isaaclab_compat import import_isaaclab_submodule
from marvin_isaac.kinematics import DEFAULT_HOME_LEFT, DEFAULT_HOME_RIGHT

ArmModelVariant = Literal["M6_CCS", "M6S_Lite_CCS"]

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_joint{i}" for i in range(1, 8))
GRIPPER_JOINT_NAMES: tuple[str, str] = ("left_gripper_joint", "right_gripper_joint")
FOLLOWER_FINGER_JOINT_NAMES: tuple[str, str] = ("left_right_finger_joint", "right_right_finger_joint")


@dataclass(frozen=True)
class MarvinProRobotSpec:
    """Pure-Python specification of Marvin Pro prim paths, USD variants, and joint maps."""

    usd_rel_path: str = "robot_usds/manipulators/Tianji/Marvin_Pro/Marvin_Pro.usda"
    arm_left_variant: ArmModelVariant = "M6_CCS"
    arm_right_variant: ArmModelVariant = "M6_CCS"
    enable_ros_graph: bool = False
    enable_sensors_variant: bool = True

    left_arm_joints: tuple[str, ...] = LEFT_ARM_JOINT_NAMES
    right_arm_joints: tuple[str, ...] = RIGHT_ARM_JOINT_NAMES
    gripper_joints: tuple[str, str] = GRIPPER_JOINT_NAMES

    # Stroke limits from `Marvin gripper/payloads/Physics/physics.usda`
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.05
    gripper_open_m: float = 0.045
    gripper_closed_m: float = 0.0

    # Prim relative paths inside `{ENV_REGEX_NS}/Robot`
    head_realsense_camera_rel_path: str = "base_link/head_realsense/head_realsense"
    head_left_camera_rel_path: str = "base_link/head_left_camera/head_left_camera"
    head_right_camera_rel_path: str = "base_link/head_right_camera/head_right_camera"

    default_joint_pos: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.default_joint_pos:
            joint_map: dict[str, float] = {}
            for idx, name in enumerate(self.left_arm_joints):
                joint_map[name] = float(DEFAULT_HOME_LEFT[idx])
            for idx, name in enumerate(self.right_arm_joints):
                joint_map[name] = float(DEFAULT_HOME_RIGHT[idx])
            joint_map["left_gripper_joint"] = self.gripper_open_m
            joint_map["right_gripper_joint"] = self.gripper_open_m
            object.__setattr__(self, "default_joint_pos", joint_map)

    @property
    def usd_variants(self) -> dict[str, str]:
        return {
            "Physics": "physx",
            "Arm_Left": self.arm_left_variant,
            "Arm_Right": self.arm_right_variant,
            "ROS": "enable" if self.enable_ros_graph else "none",
            "Robot": "robot",
            "Sensor": "sensors" if self.enable_sensors_variant else "none",
        }

    def left_ee_body_name(self) -> str:
        return "left_link7"

    def right_ee_body_name(self) -> str:
        return "right_link7"

    def resolve_usd_path(self, assets_dir: Path | str | None = None) -> Path:
        if assets_dir is None:
            assets_dir = Path(__file__).resolve().parents[3] / "assets"
        return Path(assets_dir).resolve() / self.usd_rel_path

    def opening_to_joint_pos(self, normalized_opening: float) -> float:
        """Convert normalized opening in `[0.0 (closed), 1.0 (open)]` to prismatic joint target [m]."""
        clamped = max(0.0, min(1.0, float(normalized_opening)))
        return self.gripper_closed_m + clamped * (self.gripper_open_m - self.gripper_closed_m)

    def joint_pos_to_opening(self, joint_pos_m: float) -> float:
        """Convert prismatic joint state [m] to normalized `[0.0 (closed), 1.0 (open)]`."""
        span = self.gripper_open_m - self.gripper_closed_m
        if abs(span) < 1e-9:
            return 0.0
        return max(0.0, min(1.0, (float(joint_pos_m) - self.gripper_closed_m) / span))


MARVIN_PRO_M6_SPEC = MarvinProRobotSpec(arm_left_variant="M6_CCS", arm_right_variant="M6_CCS")
MARVIN_PRO_M6S_LITE_SPEC = MarvinProRobotSpec(arm_left_variant="M6S_Lite_CCS", arm_right_variant="M6S_Lite_CCS")


def build_marvin_pro_articulation_cfg(
    spec: MarvinProRobotSpec = MARVIN_PRO_M6_SPEC,
    assets_dir: Path | str | None = None,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
) -> Any:
    """Create a native Isaac Lab `ArticulationCfg` for `Marvin_Pro.usda`.

    Requires `AppLauncher` / Isaac Lab runtime to be active.
    """
    sim_utils = import_isaaclab_submodule("sim")
    assets_mod = import_isaaclab_submodule("assets")
    actuators_mod = import_isaaclab_submodule("actuators")

    ArticulationCfg = assets_mod.ArticulationCfg
    ImplicitActuatorCfg = actuators_mod.ImplicitActuatorCfg

    usd_path = str(spec.resolve_usd_path(assets_dir))

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            variants=spec.usd_variants,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos=dict(spec.default_joint_pos),
        ),
        actuators={
            "left_arm_proximal": ImplicitActuatorCfg(
                joint_names_expr=["left_joint[1-4]"],
                effort_limit_sim={"left_joint[1-2]": 108.0, "left_joint[3-4]": 66.0},
                velocity_limit_sim=3.14159,
                stiffness=400.0,
                damping=40.0,
            ),
            "left_arm_distal": ImplicitActuatorCfg(
                joint_names_expr=["left_joint[5-7]"],
                effort_limit_sim=18.0,
                velocity_limit_sim=3.14159,
                stiffness=180.0,
                damping=18.0,
            ),
            "right_arm_proximal": ImplicitActuatorCfg(
                joint_names_expr=["right_joint[1-4]"],
                effort_limit_sim={"right_joint[1-2]": 108.0, "right_joint[3-4]": 66.0},
                velocity_limit_sim=3.14159,
                stiffness=400.0,
                damping=40.0,
            ),
            "right_arm_distal": ImplicitActuatorCfg(
                joint_names_expr=["right_joint[5-7]"],
                effort_limit_sim=18.0,
                velocity_limit_sim=3.14159,
                stiffness=180.0,
                damping=18.0,
            ),
            "grippers": ImplicitActuatorCfg(
                joint_names_expr=["left_gripper_joint", "right_gripper_joint"],
                effort_limit_sim=30.0,
                velocity_limit_sim=0.5,
                stiffness=2000.0,
                damping=100.0,
            ),
        },
        soft_joint_pos_limit_factor=0.98,
    )
