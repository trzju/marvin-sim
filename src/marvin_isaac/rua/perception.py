"""3D RGB-D camera calibration, pixel-to-base back-projection, and synthetic RGB-D renderer.

Calibrated to the exact `head_realsense` Camera prim in `Marvin_Pro.usda` (`sensors.usda`):
- Mount position in `base_link`: `(0.093443, 0.000075, 1.260600)` m
- Mount quaternion `(w, x, y, z)` in `base_link`: `(0.27059805, -0.65328145, 0.65328145, -0.27059805)`
  (Note: `sensors.usda` applies `Rx(180 deg)` for USD `-Z` optical camera, so the site frame
  directly matches the standard OpenCV optical convention: `+X` right, `+Y` down, `+Z` forward!)
- Lens intrinsics: `focalLength = 18.147562 mm`, `horizontalAperture = 24.95 mm`, `verticalAperture = 13.936 mm`
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marvin_isaac.kinematics import quat_wxyz_to_matrix


@dataclass(frozen=True)
class PinholeCameraModel:
    """Pinhole camera intrinsics and extrinsics (`T_base_cam` in OpenCV `+Z` forward optical frame)."""

    width: int = 640
    height: int = 480
    focal_length_mm: float = 18.147562
    horizontal_aperture_mm: float = 24.95
    vertical_aperture_mm: float = 13.936
    mount_pos_base: tuple[float, float, float] = (0.093443, 0.000075, 1.260600)
    mount_quat_wxyz_base: tuple[float, float, float, float] = (
        0.27059805,
        -0.65328145,
        0.65328145,
        -0.27059805,
    )

    @property
    def fx(self) -> float:
        return (self.focal_length_mm / self.horizontal_aperture_mm) * self.width

    @property
    def fy(self) -> float:
        return (self.focal_length_mm / self.vertical_aperture_mm) * self.height

    @property
    def cx(self) -> float:
        return self.width * 0.5

    @property
    def cy(self) -> float:
        return self.height * 0.5

    def intrinsic_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def extrinsic_base_from_cam(self) -> np.ndarray:
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = quat_wxyz_to_matrix(np.asarray(self.mount_quat_wxyz_base, dtype=np.float64))
        t[:3, 3] = np.asarray(self.mount_pos_base, dtype=np.float64)
        return t

    def project_base_to_pixel(self, point_base_xyz: np.ndarray) -> tuple[float, float, float]:
        """Project a 3D point in `Marvin_Pro/base_link` frame to `(u, v, z_optical_m)`."""
        t_bc = self.extrinsic_base_from_cam()
        r_cb = t_bc[:3, :3].T
        p_cam = r_cb @ (np.asarray(point_base_xyz, dtype=np.float64) - t_bc[:3, 3])
        z = float(p_cam[2])
        if z <= 1e-6:
            return (-1.0, -1.0, z)
        u = self.fx * (float(p_cam[0]) / z) + self.cx
        v = self.fy * (float(p_cam[1]) / z) + self.cy
        return (u, v, z)

    def deproject_pixel_to_base(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Back-project pixel `(u, v)` with planar depth `depth_m` (`distance_to_image_plane`) to `base_link` XYZ."""
        if depth_m <= 0.0:
            raise ValueError(f"Depth must be positive, got {depth_m}")
        x_cam = ((float(u) - self.cx) / self.fx) * float(depth_m)
        y_cam = ((float(v) - self.cy) / self.fy) * float(depth_m)
        p_cam = np.array([x_cam, y_cam, float(depth_m)], dtype=np.float64)
        t_bc = self.extrinsic_base_from_cam()
        return t_bc[:3, :3] @ p_cam + t_bc[:3, 3]

    def sample_depth_patch(self, depth_img: np.ndarray, u: int, v: int, half_window: int = 2) -> float:
        """Robust median depth sampling around `(u, v)` handling `(H, W)` or `(H, W, 1)` buffers."""
        d = np.asarray(depth_img, dtype=np.float64)
        if d.ndim == 3:
            d = d[..., 0]
        h, w = d.shape
        u_c = max(0, min(w - 1, int(round(u))))
        v_c = max(0, min(h - 1, int(round(v))))
        u0, u1 = max(0, u_c - half_window), min(w, u_c + half_window + 1)
        v0, v1 = max(0, v_c - half_window), min(h, v_c + half_window + 1)
        patch = d[v0:v1, u0:u1]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if valid.size == 0:
            return float(d[v_c, u_c])
        return float(np.median(valid))


HEAD_REALSENSE_CAMERA = PinholeCameraModel()


def render_synthetic_tabletop_rgbd(
    camera: PinholeCameraModel,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    left_ee_pos: np.ndarray,
    right_ee_pos: np.ndarray,
    table_z: float = 0.76,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized ray-plane + bounding-sphere synthetic RGB-D renderer for offline testing.

    Ensures `deproject_pixel_to_base(u, v, depth[v, u])` recovers accurate 3D coordinates
    even when running offline without NVIDIA Omniverse RTX installed.
    """
    h, w = camera.height, camera.width
    rgb = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    depth = np.full((h, w), 2.5, dtype=np.float32)

    us = (np.arange(w, dtype=np.float64) - camera.cx) / camera.fx
    vs = (np.arange(h, dtype=np.float64) - camera.cy) / camera.fy
    grid_u, grid_v = np.meshgrid(us, vs)
    dirs_cam = np.stack([grid_u, grid_v, np.ones_like(grid_u)], axis=-1)  # z_cam = 1

    t_bc = camera.extrinsic_base_from_cam()
    r_bc = t_bc[:3, :3]
    orig_b = t_bc[:3, 3]
    dirs_base = dirs_cam @ r_bc.T  # (H, W, 3), scaled such that z_cam == t_param!

    # Intersect horizontal tabletop plane z = table_z (since dirs_cam[..., 2] == 1, parameter t IS planar depth z_cam!)
    dz = dirs_base[..., 2]
    valid_plane = dz < -1e-5
    t_plane = np.where(valid_plane, (table_z - orig_b[2]) / np.where(valid_plane, dz, -1.0), 99.0)
    hit_x = orig_b[0] + t_plane * dirs_base[..., 0]
    hit_y = orig_b[1] + t_plane * dirs_base[..., 1]

    on_table = valid_plane & (t_plane > 0.1) & (hit_x >= 0.17) & (hit_x <= 0.87) & (np.abs(hit_y) <= 0.55)
    depth = np.where(on_table, t_plane.astype(np.float32), depth)
    rgb[on_table] = (76, 82, 90)

    # Goal zone rectangle on tabletop
    in_goal = (
        on_table
        & (np.abs(hit_x - goal_pos[0]) <= 0.08)
        & (np.abs(hit_y - goal_pos[1]) <= 0.08)
    )
    rgb[in_goal] = (42, 168, 74)

    # Stamp objects & EEs in z-buffer order (far to near)
    markers = [
        (np.asarray(cube_pos, dtype=np.float64), 0.026, (224, 48, 42)),
        (np.asarray(left_ee_pos, dtype=np.float64), 0.020, (240, 196, 48)),
        (np.asarray(right_ee_pos, dtype=np.float64), 0.020, (56, 172, 236)),
    ]
    markers.sort(key=lambda item: camera.project_base_to_pixel(item[0])[2], reverse=True)

    for center_b, radius_m, color in markers:
        u_px, v_px, z_c = camera.project_base_to_pixel(center_b)
        if z_c <= 0.1:
            continue
        rx = max(2, int(round(camera.fx * radius_m / z_c)))
        ry = max(2, int(round(camera.fy * radius_m / z_c)))
        u0, u1 = max(0, int(round(u_px)) - rx), min(w, int(round(u_px)) + rx + 1)
        v0, v1 = max(0, int(round(v_px)) - ry), min(h, int(round(v_px)) + ry + 1)
        if u0 >= u1 or v0 >= v1:
            continue
        patch_depth = depth[v0:v1, u0:u1]
        closer = z_c <= patch_depth
        patch_depth[closer] = np.float32(z_c)
        rgb[v0:v1, u0:u1][closer] = color

    return rgb, depth[..., None]
