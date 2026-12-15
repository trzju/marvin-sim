"""Unit tests for Marvin Pro 7-DOF dual-arm kinematics, Jacobian, IK, and USD specifications."""

from __future__ import annotations

import numpy as np

from marvin_isaac.envs import REGISTERED_TASK_SPECS
from marvin_isaac.kinematics import MarvinProKinematics
from marvin_isaac.robots import MARVIN_PRO_M6_SPEC, MARVIN_PRO_M6S_LITE_SPEC


def test_bimanual_fk_mirror_symmetry() -> None:
    kin = MarvinProKinematics(include_gripper_eef_offset=True)
    l_pos, _, _ = kin.forward_kinematics("left", kin.default_home("left"))
    r_pos, _, _ = kin.forward_kinematics("right", kin.default_home("right"))
    # Mirrored default home poses should place EEs symmetrically across the sagittal Y=0 plane
    assert np.isclose(l_pos[0], r_pos[0], atol=1e-4)
    assert np.isclose(l_pos[1], -r_pos[1], atol=1e-4)
    assert np.isclose(l_pos[2], r_pos[2], atol=1e-4)
    # Must sit forward (+X) above the z=0.76m tabletop
    assert l_pos[0] > 0.25
    assert l_pos[2] > 0.78


def test_analytical_jacobian_matches_finite_difference() -> None:
    kin = MarvinProKinematics(include_gripper_eef_offset=True)
    q = np.array([0.2, 0.45, -0.35, -1.1, 0.25, -0.3, 0.15], dtype=np.float64)
    jac = kin.jacobian("left", q)
    eps = 1e-6
    num_jac_pos = np.zeros((3, 7), dtype=np.float64)
    for i in range(7):
        dq = np.zeros(7, dtype=np.float64)
        dq[i] = eps
        p_plus, _, _ = kin.forward_kinematics("left", q + dq)
        p_minus, _, _ = kin.forward_kinematics("left", q - dq)
        num_jac_pos[:, i] = (p_plus - p_minus) / (2.0 * eps)
    assert np.allclose(jac[:3, :], num_jac_pos, atol=1e-5)


def test_ik_reaches_tabletop_and_handover_targets() -> None:
    kin = MarvinProKinematics(include_gripper_eef_offset=True)
    left_cube_target = np.array([0.48, 0.16, 0.785])
    q_l, ok_l, err_l = kin.solve_ik("left", left_cube_target, position_only=True)
    assert ok_l and err_l < 1.5e-3
    assert np.all(q_l >= kin.joint_lower - 1e-6) and np.all(q_l <= kin.joint_upper + 1e-6)

    handover_pt = np.array([0.46, 0.0, 0.94])
    _, ok_hl, err_hl = kin.solve_ik("left", handover_pt, position_only=True)
    _, ok_hr, err_hr = kin.solve_ik("right", handover_pt, position_only=True)
    assert ok_hl and ok_hr and err_hl < 1.5e-3 and err_hr < 1.5e-3

    right_goal_target = np.array([0.48, -0.22, 0.80])
    _, ok_r, err_r = kin.solve_ik("right", right_goal_target, position_only=True)
    assert ok_r and err_r < 1.5e-3


def test_robot_and_task_specs_match_usd_schema() -> None:
    assert MARVIN_PRO_M6_SPEC.usd_variants == {
        "Physics": "physx",
        "Arm_Left": "M6_CCS",
        "Arm_Right": "M6_CCS",
        "ROS": "none",
        "Robot": "robot",
        "Sensor": "sensors",
    }
    assert MARVIN_PRO_M6S_LITE_SPEC.usd_variants["Arm_Left"] == "M6S_Lite_CCS"
    assert len(MARVIN_PRO_M6_SPEC.default_joint_pos) == 16
    assert np.isclose(MARVIN_PRO_M6_SPEC.joint_pos_to_opening(MARVIN_PRO_M6_SPEC.opening_to_joint_pos(0.73)), 0.73)
    assert "Isaac-MarvinPro-Handover-IK-Rel-v0" in REGISTERED_TASK_SPECS
