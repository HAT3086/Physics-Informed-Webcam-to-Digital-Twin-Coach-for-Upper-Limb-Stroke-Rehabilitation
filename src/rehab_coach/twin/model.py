"""Anatomical seated upper-body MuJoCo MJCF builder and model loader."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rehab_coach.vision.landmarks import (
    IDX_LEFT_ELBOW,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
)

if TYPE_CHECKING:
    from rehab_coach.vision.calibration import CalibrationBaseline

JOINT_NAMES: tuple[str, ...] = (
    "lumbar_flexion",
    "lumbar_lateral_bend",
    "lumbar_rotation",
    "left_clavicle_elevation",
    "left_shoulder_flexion",
    "left_shoulder_abduction",
    "left_shoulder_rotation",
    "left_elbow_flexion",
    "right_clavicle_elevation",
    "right_shoulder_flexion",
    "right_shoulder_abduction",
    "right_shoulder_rotation",
    "right_elbow_flexion",
)

TRACKED_SITE_NAMES: tuple[str, ...] = (
    "site_left_shoulder",
    "site_right_shoulder",
    "site_left_elbow",
    "site_right_elbow",
    "site_left_wrist",
    "site_right_wrist",
)

TRACKED_LANDMARK_INDICES: tuple[int, ...] = (
    IDX_LEFT_SHOULDER,
    IDX_RIGHT_SHOULDER,
    IDX_LEFT_ELBOW,
    IDX_RIGHT_ELBOW,
    IDX_LEFT_WRIST,
    IDX_RIGHT_WRIST,
)

LOAD_INDICATOR_GEOMS: dict[str, str] = {
    "lumbar": "geom_load_lumbar",
    "left_shoulder": "geom_load_left_shoulder",
    "right_shoulder": "geom_load_right_shoulder",
    "left_elbow": "geom_load_left_elbow",
    "right_elbow": "geom_load_right_elbow",
}


def _deg(angle_deg: float) -> float:
    return math.radians(angle_deg)


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(np.clip(value, lo, hi))


@dataclass(slots=True)
class Anthropometry:
    """Subject-specific upper-body segment dimensions and mass."""

    body_mass_kg: float = 75.0
    torso_length_m: float = 0.50
    shoulder_width_m: float = 0.38
    left_upper_arm_m: float = 0.30
    right_upper_arm_m: float = 0.30
    left_forearm_m: float = 0.25
    right_forearm_m: float = 0.25

    @classmethod
    def from_calibration_baseline(
        cls,
        baseline: CalibrationBaseline,
        body_mass_kg: float = 75.0,
    ) -> Anthropometry:
        """Build physiologically clamped anthropometry from a webcam calibration baseline."""
        return cls(
            body_mass_kg=_clamp(body_mass_kg, 35.0, 150.0),
            torso_length_m=_clamp(baseline.torso_length_m, 0.35, 0.70),
            shoulder_width_m=_clamp(baseline.shoulder_width_m, 0.25, 0.55),
            left_upper_arm_m=_clamp(baseline.left_upper_arm_m, 0.18, 0.45),
            right_upper_arm_m=_clamp(baseline.right_upper_arm_m, 0.18, 0.45),
            left_forearm_m=_clamp(baseline.left_forearm_m, 0.15, 0.40),
            right_forearm_m=_clamp(baseline.right_forearm_m, 0.15, 0.40),
        )


def _arm_mjcf(
    side: str,
    sign_y: float,
    sternum_y: float,
    torso_len: float,
    clavicle_len: float,
    upper_arm_len: float,
    forearm_len: float,
    clavicle_mass: float,
    upper_arm_mass: float,
    forearm_mass: float,
) -> str:
    """Generate MJCF XML subtree for left (sign_y=+1) or right (sign_y=-1) clavicle+arm."""
    clav_axis = "1 0 0" if sign_y > 0 else "-1 0 0"
    abd_axis = "1 0 0" if sign_y > 0 else "-1 0 0"
    rot_axis = "0 0 1" if sign_y > 0 else "0 0 -1"
    clav_end_y = sign_y * clavicle_len

    return f"""
        <body name="{side}_clavicle" pos="0 {sternum_y:.4f} {torso_len - 0.02:.4f}">
          <inertial pos="0 {clav_end_y * 0.5:.4f} 0" mass="{clavicle_mass:.4f}" diaginertia="0.001 0.001 0.001"/>
          <joint name="{side}_clavicle_elevation" type="hinge" axis="{clav_axis}" range="{_deg(-10):.4f} {_deg(30):.4f}" stiffness="45.0" damping="2.5"/>
          <geom name="geom_{side}_clavicle" type="capsule" fromto="0 0 0 0 {clav_end_y:.4f} 0" size="0.022" rgba="0.72 0.78 0.86 1" contype="0" conaffinity="0"/>
          <body name="{side}_upper_arm" pos="0 {clav_end_y:.4f} 0">
            <inertial pos="0 0 {-upper_arm_len * 0.44:.4f}" mass="{upper_arm_mass:.4f}" diaginertia="0.015 0.015 0.004"/>
            <site name="site_{side}_shoulder" pos="0 0 0" size="0.016" rgba="1 1 1 0.4"/>
            <geom name="geom_load_{side}_shoulder" type="sphere" pos="0 0 0" size="0.044" rgba="0.2 0.85 0.35 1" contype="0" conaffinity="0"/>
            <joint name="{side}_shoulder_flexion" type="hinge" axis="0 -1 0" range="{_deg(-45):.4f} {_deg(175):.4f}" stiffness="1.5" damping="1.0"/>
            <joint name="{side}_shoulder_abduction" type="hinge" axis="{abd_axis}" range="{_deg(-20):.4f} {_deg(165):.4f}" stiffness="1.5" damping="1.0"/>
            <joint name="{side}_shoulder_rotation" type="hinge" axis="{rot_axis}" range="{_deg(-80):.4f} {_deg(80):.4f}" stiffness="1.0" damping="0.8"/>
            <geom name="geom_{side}_upper_arm" type="capsule" fromto="0 0 0 0 0 {-upper_arm_len:.4f}" size="0.032" rgba="0.32 0.54 0.82 1" contype="0" conaffinity="0"/>
            <body name="{side}_forearm" pos="0 0 {-upper_arm_len:.4f}">
              <inertial pos="0 0 {-forearm_len * 0.43:.4f}" mass="{forearm_mass:.4f}" diaginertia="0.010 0.010 0.002"/>
              <site name="site_{side}_elbow" pos="0 0 0" size="0.015" rgba="1 1 1 0.4"/>
              <geom name="geom_load_{side}_elbow" type="sphere" pos="0 0 0" size="0.036" rgba="0.2 0.85 0.35 1" contype="0" conaffinity="0"/>
              <joint name="{side}_elbow_flexion" type="hinge" axis="0 -1 0" range="0.0 {_deg(145):.4f}" stiffness="1.0" damping="0.6"/>
              <geom name="geom_{side}_forearm" type="capsule" fromto="0 0 0 0 0 {-forearm_len:.4f}" size="0.025" rgba="0.45 0.68 0.90 1" contype="0" conaffinity="0"/>
              <site name="site_{side}_wrist" pos="0 0 {-forearm_len:.4f}" size="0.016" rgba="0.95 0.95 0.95 0.8"/>
              <geom name="geom_{side}_hand" type="sphere" pos="0 0 {-forearm_len:.4f}" size="0.028" rgba="0.72 0.78 0.86 1" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>"""


def build_upper_body_mjcf(anthro: Anthropometry) -> str:
    """Build a seated anatomical upper-body MuJoCo XML specification."""
    m = anthro.body_mass_kg
    torso_len = anthro.torso_length_m
    sternum_offset_y = min(0.04, 0.12 * anthro.shoulder_width_m)
    clavicle_len = max(0.06, 0.5 * anthro.shoulder_width_m - sternum_offset_y)

    # Winter (2009) upper-body segment mass fractions
    torso_mass = 0.497 * m
    head_mass = 0.081 * m
    clavicle_mass = 0.005 * m
    upper_arm_mass = 0.028 * m
    forearm_mass = 0.022 * m

    left_arm_xml = _arm_mjcf(
        side="left",
        sign_y=1.0,
        sternum_y=sternum_offset_y,
        torso_len=torso_len,
        clavicle_len=clavicle_len,
        upper_arm_len=anthro.left_upper_arm_m,
        forearm_len=anthro.left_forearm_m,
        clavicle_mass=clavicle_mass,
        upper_arm_mass=upper_arm_mass,
        forearm_mass=forearm_mass,
    )
    right_arm_xml = _arm_mjcf(
        side="right",
        sign_y=-1.0,
        sternum_y=-sternum_offset_y,
        torso_len=torso_len,
        clavicle_len=clavicle_len,
        upper_arm_len=anthro.right_upper_arm_m,
        forearm_len=anthro.right_forearm_m,
        clavicle_mass=clavicle_mass,
        upper_arm_mass=upper_arm_mass,
        forearm_mass=forearm_mass,
    )

    return f"""<mujoco model="seated_upper_body_twin">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.81" timestep="0.01"/>
  <statistic center="0 0 0.28" extent="1.05"/>
  <default>
    <joint armature="0.002"/>
  </default>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.16 0.18 0.22" rgb2="0.20 0.23 0.28"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" texuniform="true" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="1.5 0.5 2.2" dir="-0.5 -0.2 -1" directional="true"/>
    <geom name="floor" type="plane" pos="0 0 -0.45" size="2.0 2.0 0.1" material="grid_mat" contype="0" conaffinity="0"/>

    <!-- Fixed seated pelvis & chair base -->
    <body name="pelvis" pos="0 0 0">
      <geom name="geom_seat" type="box" pos="-0.02 0 -0.07" size="0.18 0.20 0.03" rgba="0.25 0.28 0.34 1" contype="0" conaffinity="0"/>
      <geom name="geom_backrest" type="box" pos="-0.17 0 0.20" size="0.02 0.17 0.22" rgba="0.22 0.25 0.31 0.85" contype="0" conaffinity="0"/>
      <geom name="geom_pelvis" type="capsule" fromto="0 -0.11 0 0 0.11 0" size="0.055" rgba="0.30 0.36 0.46 1" contype="0" conaffinity="0"/>

      <body name="torso" pos="0 0 0.02">
        <inertial pos="0 0 {torso_len * 0.50:.4f}" mass="{torso_mass:.4f}" diaginertia="1.15 1.05 0.38"/>
        <geom name="geom_load_lumbar" type="sphere" pos="0 0 0.02" size="0.062" rgba="0.2 0.85 0.35 1" contype="0" conaffinity="0"/>
        <joint name="lumbar_flexion" type="hinge" axis="0 1 0" range="{_deg(-30):.4f} {_deg(60):.4f}" stiffness="40.0" damping="4.0"/>
        <joint name="lumbar_lateral_bend" type="hinge" axis="1 0 0" range="{_deg(-35):.4f} {_deg(35):.4f}" stiffness="40.0" damping="4.0"/>
        <joint name="lumbar_rotation" type="hinge" axis="0 0 1" range="{_deg(-45):.4f} {_deg(45):.4f}" stiffness="35.0" damping="3.0"/>
        <geom name="geom_spine" type="capsule" fromto="0 0 0.02 0 0 {torso_len:.4f}" size="0.068" rgba="0.34 0.44 0.58 1" contype="0" conaffinity="0"/>

        <!-- Rigid head/neck mass at top of torso -->
        <body name="head" pos="0 0 {torso_len + 0.12:.4f}">
          <inertial pos="0 0 0.04" mass="{head_mass:.4f}" diaginertia="0.035 0.035 0.025"/>
          <geom name="geom_neck" type="capsule" fromto="0 0 -0.12 0 0 -0.02" size="0.035" rgba="0.68 0.74 0.82 1" contype="0" conaffinity="0"/>
          <geom name="geom_head" type="sphere" pos="0 0 0.05" size="0.085" rgba="0.72 0.78 0.86 1" contype="0" conaffinity="0"/>
          <geom name="geom_visor" type="box" pos="0.078 0 0.055" size="0.015 0.048 0.018" rgba="0.24 0.34 0.48 1" contype="0" conaffinity="0"/>
        </body>
        {left_arm_xml}
        {right_arm_xml}
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def load_upper_body_model(
    anthro: Anthropometry | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the upper-body MJCF and return ``(model, data)`` in neutral forward state."""
    xml = build_upper_body_mjcf(anthro or Anthropometry())
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


_INPLACE_MODEL_ATTRS: tuple[str, ...] = (
    "body_pos",
    "body_ipos",
    "body_mass",
    "body_inertia",
    "site_pos",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_rbound",
    "geom_aabb",
)


def apply_anthropometry_inplace(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    anthro: Anthropometry,
) -> None:
    """Update segment dimensions and inertias on an existing ``MjModel`` without replacing it."""
    ref_model, _ = load_upper_body_model(anthro)
    for attr in _INPLACE_MODEL_ATTRS:
        getattr(model, attr)[:] = getattr(ref_model, attr)
    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)
