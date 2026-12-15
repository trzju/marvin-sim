"""Marvin Pro robot articulation specifications and Isaac Lab builders."""

from .marvin_pro_cfg import (
    FOLLOWER_FINGER_JOINT_NAMES,
    GRIPPER_JOINT_NAMES,
    LEFT_ARM_JOINT_NAMES,
    MARVIN_PRO_M6_SPEC,
    MARVIN_PRO_M6S_LITE_SPEC,
    RIGHT_ARM_JOINT_NAMES,
    ArmModelVariant,
    MarvinProRobotSpec,
    build_marvin_pro_articulation_cfg,
)

__all__ = [
    "ArmModelVariant",
    "FOLLOWER_FINGER_JOINT_NAMES",
    "GRIPPER_JOINT_NAMES",
    "LEFT_ARM_JOINT_NAMES",
    "MARVIN_PRO_M6_SPEC",
    "MARVIN_PRO_M6S_LITE_SPEC",
    "MarvinProRobotSpec",
    "RIGHT_ARM_JOINT_NAMES",
    "build_marvin_pro_articulation_cfg",
]
