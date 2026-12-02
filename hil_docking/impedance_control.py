#!/usr/bin/env python3
"""
impedance_control.py — free-floating spacecraft docking with an end-effector impedance controller (MuJoCo, zero g).

What is modelled
-------------------------------------------------------------
* Chaser: free-floating base + the user's 3R planar arm (masses/geometry as written in imp_bot_hil.xml:
  base 10+15 kg, links 10/10/6 kg, EE 4 kg). The EE carries a wrist F/T sensor and a docking PROBE.
* Target: free-floating body (default 200 kg, as in free_sphere.sdf) with a conical DROGUE + socket.
  (Earlier demos: a flat plate pushing a 2 kg sphere, masses scaled x0.1.)
* Contact probe<->drogue: computed analytically on the exact geometry (surfaces of revolution) with a
  Hunt-Crossley law  F = k d^n [1 + 8(1-e)/(5e) * d_dot/v_in]  (Flores 2011; physical stiffness k,
  exponent n, restitution e; never "sticky") + regularised Coulomb friction, applied equal and opposite
  to both bodies at the contact point. Physical units, independent of MuJoCo's mass-dependent soft
  contact. (Earlier demos: Gazebo kp/kd copied into solref.)
* Capture latch: engages only when the probe tip reaches the socket bottom, is centred, and the
  relative speed is below the mechanism limit; the weld uses the CORRECT relative pose (position AND
  orientation). (Earlier demo: latched at the first 0.5 N touch, relative rotation ignored.)
* Virtual wrist F/T sensor (6-axis, 500 Hz) with measured ATI Axia80 noise levels (optional drift).

Controller (planar task: EE x, z, pitch; 3 joints)  — exact free-floating dynamics
-----------------------------------------------------------------------------------
Reduced joint-space dynamics of a free-floating (or thruster-held) base (Umetani-Yoshida generalized
Jacobian / Nakanishi-Yoshida impedance):
    H* = Hm - Hbm^T Hb^-1 Hbm,   J* = Jm - Jb Hb^-1 Hbm,   c* = cm - Hbm^T Hb^-1 (cb - Qb)
    H* qdd_m + c* = tau + J*^T F
  mode 'compliance' (SENSORLESS — no F/T data needed):
    tau = J*^T [ K (x_d - x) - D xdot ] + c*
  mode 'impedance' (inertia shaping with the wrist F/T sensor):
    xdd_d = Md^-1 [ F + K (x_d - x) - D xdot ]
    qdd_m = J*^-1 [ xdd_d - Jb Hb^-1 (Qb + Jb^T F - cb) - Jdot qdot ],   tau = H* qdd_m + c* - J*^T F
The controller uses its OWN model copy (optionally with mass errors) — not the simulator's truth.
Gains 'auto': designed from the docking specs (approach speed, allowed EE stroke, masses):
    m_red = m_t m_c/(m_t+m_c),  K = m_red (v_max/stroke)^2,  D = 2 zeta sqrt(K m_red)   (no rebound for zeta>=1)

Run
---
  ros2 launch hil_docking impedance_control.launch.py                (viewer + ROS topics)
  python3 impedance_control.py --no-ros --headless                     (one scenario, files only)
  python3 impedance_control.py --no-ros --headless --sweep             (Monte Carlo robustness sweep)
  python3 impedance_control.py --write-model models/impedance_control_docking.xml
Outputs: $HIL_DOCKING_LOG_DIR (default ~/hil_docking_logs)/<stamp>/ (CSV, summary.json, plots, generated model).
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

LOG_ROOT = Path(os.environ.get("HIL_DOCKING_LOG_DIR", Path.home() / "hil_docking_logs"))


# =====================================================================================
# Parameters (all overridable from ROS params / CLI / YAML)
# =====================================================================================
@dataclass
class Params:
    # --- chaser (masses as written in imp_bot_hil.xml) ---
    base_cyl_mass: float = 10.0
    base_cube_mass: float = 15.0
    link_masses: tuple = (10.0, 10.0, 6.0)
    ee_mass: float = 4.0
    q0: tuple = (0.0, 0.0, 0.0)
    tau_limits: tuple = (40.0, 30.0, 15.0)
    # --- target ---
    target_mass: float = 200.0
    target_radius: float = 0.10
    # --- docking interface (probe on chaser, drogue on target) [m] ---
    probe_tip_radius: float = 0.015
    probe_length: float = 0.12
    drogue_mouth_radius: float = 0.06
    drogue_throat_radius: float = 0.022
    drogue_funnel_depth: float = 0.065
    drogue_socket_depth: float = 0.03
    drogue_face_outer_radius: float = 0.085
    # --- contact law (Hunt-Crossley) ---
    contact_k: float = 2.0e5          # N/m^n (interface/mechanism stiffness)
    contact_n: float = 1.0            # 1 = linear interface spring, 1.5 = Hertz
    restitution: float = 0.5
    friction: float = 0.1
    # --- capture latch ---
    capture_max_speed: float = 0.15   # m/s, mechanism limit
    capture_max_radial: float = 0.004 # m, tip centre offset in the socket
    capture_depth_tol: float = 0.002  # m (kept for reference; seating is detected by bottom contact)
    latch_close_speed: float = 0.01   # m/s, latch closes once relative motion is arrested
    # --- scenario ---
    approach_velocity: float = 0.05   # m/s, target toward chaser
    initial_gap: float = 0.30         # m, probe tip to drogue mouth (visible approach)
    lateral_offset: float = 0.0       # m (world z)
    misalignment_deg: float = 0.0     # drogue axis rotated about world y
    duration: float = 8.0             # s of simulated time; <= 0 = run until you close the window / Ctrl+C
    drive_mode: str = "sim"           # 'sim' scripted approach | 'sensor' real F/T pushes the target (HIL)
    sensor_force_scale: float = 1.0
    sensor_deadband: float = 1.0           # N; idle drift of the real sensor reached ~1 N after tare
    sensor_bias_tau: float = 3.0           # s; while |F| < deadband the zero point follows the drift
    sensor_bias_tau_active: float = 30.0   # s; slower following while above the deadband (a stuck offset
                                           #    fades out, a real push of a few seconds is barely affected)
    hil_reset_distance: float = 1.0        # m; HIL: target farther than this from the PROBE (flew away) -> reset
    # --- controller ---
    controller_mode: str = "impedance"    # 'impedance' (wrist F/T feedback) | 'compliance' | 'none'
    base_mode: str = "free"               # 'free' (no thrusters) | 'hold' (thrusters always on) |
                                          # 'capture' (realistic: hold on approach -> FREE DRIFT from
                                          #  freedrift_distance before contact -> re-enable rigidize_delay after
                                          #  the latch closes -> stabilise the stack where it is)
    freedrift_distance: float = 0.05      # m, probe tip to drogue mouth where thrusters are inhibited
    rigidize_delay: float = 1.0           # s after latch before thrusters are re-enabled
    gains: str = "auto"                   # 'auto' (designed) | 'manual'
    K: tuple = (60.0, 60.0, 6.0)          # manual: N/m, N/m, Nm/rad
    D: tuple = (120.0, 120.0, 6.0)
    Md: tuple = (5.0, 5.0, 0.2)           # impedance-mode virtual inertia if impedance_inertia='manual'
    impedance_inertia: str = "natural"    # 'natural' = EE's own effective inertia (recommended: shaping it
                                          # BELOW natural against a stiff contact saturates and bounces)
    design_max_velocity: float = 0.10     # m/s  (gain design point)
    design_stroke: float = 0.10           # m    (allowed EE deflection at design_max_velocity)
    design_zeta: float = 1.0
    lateral_stiffness_ratio: float = 0.5  # Kz = ratio * Kx (lateral compliance helps funnel guidance)
    pitch_lever: float = 0.15             # m, Ktheta = Kx * lever^2
    force_filter_hz: float = 60.0
    model_mass_error: float = 0.0         # controller model masses x (1+err)  (robustness tests)
    # --- thrusters (base_mode 'hold') ---
    thruster_force_max: float = 20.0      # N per axis
    thruster_torque_max: float = 5.0      # Nm per axis
    thruster_bandwidth: float = 2.0       # rad/s; gains scale with the mass/inertia being held
    thruster_zeta: float = 1.0            # critically damped station-keeping
    # --- virtual F/T sensor (ATI Axia80, measured) ---
    sensor_rate_hz: float = 500.0
    sensor_noise_force: float = 0.03      # N (std)
    sensor_noise_torque: float = 0.0008   # Nm (std)
    sensor_drift_force: float = 0.0       # N/min
    # --- numerics ---
    physics_dt: float = 0.0005
    control_hz: float = 500.0
    seed: int = 0


# =====================================================================================
# Model generation (MJCF) — the same 3R arm as imp_bot_hil.xml + probe/drogue
# =====================================================================================
def _quat_from_two_vectors(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        return Rot.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_quat()[[3, 0, 1, 2]]
    q = np.r_[1 + c, v]; return q / np.linalg.norm(q)          # [w x y z]


def build_mjcf(p: Params) -> str:
    L1, L2, L3 = p.link_masses
    tip = p.probe_tip_radius
    Rm, Rt, Lf, Ls, Ro = (p.drogue_mouth_radius, p.drogue_throat_radius, p.drogue_funnel_depth,
                          p.drogue_socket_depth, p.drogue_face_outer_radius)
    Rh = p.target_radius
    x_bottom = -(Rh + 0.006)                  # socket bottom just outside the hull
    x_mouth = x_bottom - Ls - Lf              # mouth plane (drogue frame origin), axis = +x local
    # visual funnel slats (no collision: contact is analytic)
    slats = []
    n_s = 24
    gen = np.array([Lf, Rt - Rm])            # generatrix in (a, rho)
    glen = float(np.linalg.norm(gen))
    for k in range(n_s):
        phi = 2 * np.pi * k / n_s
        u = np.array([0, np.cos(phi), np.sin(phi)])
        mid = np.array([x_mouth + Lf / 2, 0, 0]) + u * (Rm + Rt) / 2
        d = np.array([gen[0], 0, 0]) + u * gen[1]
        q = _quat_from_two_vectors([1, 0, 0], d)
        w = 2 * np.pi * (Rm + Rt) / 2 / n_s * 0.75
        slats.append(f'<geom type="box" size="{glen/2:.5f} {w/2:.5f} 0.0015" pos="{mid[0]:.5f} {mid[1]:.5f} {mid[2]:.5f}" '
                     f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" rgba="0.95 0.75 0.2 1" contype="0" conaffinity="0" mass="0"/>')
    slats = "\n        ".join(slats)
    return f"""<mujoco model="impedance_control_docking">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 0" integrator="implicitfast" timestep="{p.physics_dt}"/>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.1 0.005 0.0001"/>
    <default class="arm"><joint type="hinge" axis="0 1 0" armature="0.01"/></default>
  </default>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="0"/>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.4 0.4 0.4"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.62 0.72" rgb2="0.20 0.24 0.30" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.28 0.30 0.34" rgb2="0.38 0.41 0.46" width="512" height="512"/>
    <material name="gridmat" texture="grid" texrepeat="10 10" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="2 2 4" dir="-0.4 -0.4 -1" diffuse="0.7 0.7 0.7" castshadow="false"/>
    <geom name="ground_grid" type="plane" size="8 8 0.1" pos="0 0 -1.5" material="gridmat" contype="0" conaffinity="0"/>
    <body name="chaser_base" pos="0 0 0">
      <freejoint name="base_free"/>
      <geom name="base_cyl" type="cylinder" size="0.06 0.025" pos="0 0 1.0" mass="{p.base_cyl_mass}" rgba="0.9 0.1 0.1 1"/>
      <geom name="base_cube" type="box" size="0.25 0.25 0.25" pos="-0.22 0 1.025" mass="{p.base_cube_mass}" rgba="0.3 0.3 0.3 1"/>
      <body name="link1" pos="0 0 1.02" euler="0 -1.047 0">
        <joint name="joint1" class="arm" range="-3.14 3.14" damping="0.02" frictionloss="0.005"/>
        <geom name="l1" type="box" size="0.45 0.02 0.02" pos="0.45 0 0.02" mass="{L1}" rgba="0.2 0.2 0.9 1"/>
        <body name="link2" pos="0.90 0 0.02" euler="0 2.094 0">
          <joint name="joint2" class="arm" range="-2.62 2.62" damping="0.02" frictionloss="0.005"/>
          <geom name="l2" type="box" size="0.45 0.02 0.02" pos="0.45 0 0.02" mass="{L2}" rgba="0.1 0.9 0.1 1"/>
          <body name="link3" pos="0.90 0 0.02" euler="0 -1.047 0">
            <joint name="joint3" class="arm" range="-2.62 2.62" damping="0.01" frictionloss="0.002"/>
            <geom name="l3" type="box" size="0.45 0.0175 0.0175" pos="0.30 0 0.02" mass="{L3}" rgba="0.9 0.9 0.9 1"/>
            <geom name="ee_plate" type="box" size="0.01 0.05 0.05" pos="0.77 0 0.02" mass="{p.ee_mass * 0.8}" rgba="0.8 0.8 0.8 1"/>
            <geom name="ft_sensor_vis" type="cylinder" size="0.04 0.0127" pos="0.7927 0 0.02" euler="0 1.5708 0" mass="{p.ee_mass * 0.1}" rgba="0.75 0.75 0.78 1" contype="0" conaffinity="0"/>
            <site name="ft_sensor" pos="0.8054 0 0.02" size="0.01" rgba="1 0.8 0 1"/>
            <geom name="probe_shaft" type="capsule" fromto="0.8054 0 0.02 {0.8054 + p.probe_length:.4f} 0 0.02" size="0.008" mass="{p.ee_mass * 0.05}" rgba="0.85 0.85 0.9 1" contype="0" conaffinity="0"/>
            <geom name="probe_tip" type="sphere" size="{tip}" pos="{0.8054 + p.probe_length:.4f} 0 0.02" mass="{p.ee_mass * 0.05}" rgba="0.9 0.2 0.2 1" contype="0" conaffinity="0"/>
            <site name="probe_tip" pos="{0.8054 + p.probe_length:.4f} 0 0.02" size="0.004" rgba="0 1 0 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="target" pos="3 0 1">
      <freejoint name="target_free"/>
      <geom name="target_hull" type="sphere" size="{Rh}" mass="{p.target_mass}" rgba="1.0 0.4 0.0 1"/>
      <geom name="drogue_back" type="cylinder" size="{Ro:.4f} 0.003" pos="{x_bottom - 0.003:.5f} 0 0" euler="0 1.5708 0" mass="0" rgba="0.6 0.6 0.65 1" contype="0" conaffinity="0"/>
      <geom name="drogue_socket" type="cylinder" size="{Rt + 0.002:.4f} {Ls / 2:.4f}" pos="{x_bottom - Ls / 2:.5f} 0 0" euler="0 1.5708 0" mass="0" rgba="0.3 0.3 0.35 0.35" contype="0" conaffinity="0"/>
      <geom name="drogue_face" type="cylinder" size="{Ro:.4f} 0.002" pos="{x_mouth - 0.002:.5f} 0 0" euler="0 1.5708 0" mass="0" rgba="0.95 0.75 0.2 0.25" contype="0" conaffinity="0"/>
        {slats}
      <site name="drogue_mouth" pos="{x_mouth:.5f} 0 0" size="0.004" rgba="0 0 1 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="joint1" ctrlrange="{-p.tau_limits[0]} {p.tau_limits[0]}"/>
    <motor name="m2" joint="joint2" ctrlrange="{-p.tau_limits[1]} {p.tau_limits[1]}"/>
    <motor name="m3" joint="joint3" ctrlrange="{-p.tau_limits[2]} {p.tau_limits[2]}"/>
  </actuator>
  <equality><weld name="dock_latch" body1="link3" body2="target" active="false" solref="0.005 1"/></equality>
</mujoco>"""


# =====================================================================================
# Analytic probe/drogue contact (Hunt-Crossley + Coulomb)
# =====================================================================================
def _closest_on_segment(c, p0, p1):
    d = p1 - p0
    t = float(np.clip(np.dot(c - p0, d) / np.dot(d, d), 0.0, 1.0))
    return p0 + t * d


class DrogueContact:
    """Probe = spheres on link3 (tip + 3 shaft spheres); drogue = surfaces of revolution in the target."""

    def __init__(self, sim, p: Params):
        self.p = p
        m = sim.m
        tipx = 0.8054 + p.probe_length
        self.spheres = [(np.array([tipx, 0, 0.02]), p.probe_tip_radius)]
        for f in (0.25, 0.5, 0.75):
            self.spheres.append((np.array([0.8054 + f * p.probe_length, 0, 0.02]), 0.008))
        Rm, Rt, Lf, Ls, Ro = (p.drogue_mouth_radius, p.drogue_throat_radius, p.drogue_funnel_depth,
                              p.drogue_socket_depth, p.drogue_face_outer_radius)
        P = lambda a, r: np.array([a, r])
        # (a, rho) segments: face annulus, funnel cone, socket wall, socket bottom
        self.segments = [("face", P(0, Rm), P(0, Ro)), ("funnel", P(0, Rm), P(Lf, Rt)),
                         ("socket", P(Lf, Rt), P(Lf + Ls, Rt)), ("bottom", P(Lf + Ls, Rt), P(Lf + Ls, 0.0))]
        self.depth_bottom = Lf + Ls
        self.b_probe = m.body("link3").id
        self.b_target = m.body("target").id
        self.s_mouth = m.site("drogue_mouth").id
        self.v_in = {}
        self.jp = np.zeros((3, m.nv)); self.jr = np.zeros((3, m.nv))
        self.jp2 = np.zeros((3, m.nv))

    def _point_vel(self, m, d, body, point, jac):
        mujoco.mj_jac(m, d, jac, None, point, body)
        return jac @ d.qvel

    def compute(self, m, d, qfrc_out):
        """Adds contact generalized forces into qfrc_out. Returns list of contacts and the probe wrench."""
        p = self.p
        contacts = []
        mouth = d.site_xpos[self.s_mouth].copy(); Rd = d.site_xmat[self.s_mouth].reshape(3, 3)
        ea = Rd[:, 0]
        Rl = d.xmat[self.b_probe].reshape(3, 3); pl = d.xpos[self.b_probe]
        for i, (loc, r) in enumerate(self.spheres):
            c = pl + Rl @ loc
            rel = c - mouth
            a = float(rel @ ea); radial = rel - a * ea; rho = float(np.linalg.norm(radial))
            if a < -r - 0.01 or a > self.depth_bottom + r + 0.01 or rho > p.drogue_face_outer_radius + r + 0.01:
                for j in range(len(self.segments)):
                    self.v_in.pop((i, j), None)
                continue
            u = radial / rho if rho > 1e-9 else Rd[:, 1]
            C = np.array([a, rho])
            seen = []
            for j, (name, s0, s1) in enumerate(self.segments):
                Q = _closest_on_segment(C, s0, s1)
                if any(np.linalg.norm(Q - q0) < 1e-7 for q0 in seen):   # shared corner: count once
                    continue
                seen.append(Q)
                dv = C - Q; dist = float(np.linalg.norm(dv))
                delta = r - dist
                if delta <= 0.0 or dist < 1e-12:
                    self.v_in.pop((i, j), None)
                    continue
                n2 = dv / dist
                normal = n2[0] * ea + n2[1] * u                     # from wall toward sphere centre
                point = mouth + Q[0] * ea + Q[1] * u
                v_rel = (self._point_vel(m, d, self.b_probe, point, self.jp)
                         - self._point_vel(m, d, self.b_target, point, self.jp2))
                ddot = -float(v_rel @ normal)                       # penetration rate
                key = (i, j)
                if key not in self.v_in:
                    self.v_in[key] = max(abs(ddot), 1e-3)
                e = max(p.restitution, 0.05)
                Fn = p.contact_k * delta ** p.contact_n * (1.0 + 8.0 * (1.0 - e) / (5.0 * e) * ddot / self.v_in[key])
                Fn = max(Fn, 0.0)
                vt = v_rel - (v_rel @ normal) * normal; svt = float(np.linalg.norm(vt))
                Ft = -p.friction * Fn * math.tanh(svt / 1e-3) * (vt / svt) if svt > 1e-12 else np.zeros(3)
                f = Fn * normal + Ft                                 # force ON the probe
                mujoco.mj_applyFT(m, d, f, np.zeros(3), point, self.b_probe, qfrc_out)
                mujoco.mj_applyFT(m, d, -f, np.zeros(3), point, self.b_target, qfrc_out)
                contacts.append(dict(sphere=i, surface=name, delta=delta, Fn=Fn, f=f, point=point))
        return contacts

    def tip_state(self, m, d):
        """Probe tip position in the drogue frame: axial depth a, radial offset rho."""
        mouth = d.site_xpos[self.s_mouth]; Rd = d.site_xmat[self.s_mouth].reshape(3, 3)
        loc, r = self.spheres[0]
        c = d.xpos[self.b_probe] + d.xmat[self.b_probe].reshape(3, 3) @ loc
        rel = c - mouth; a = float(rel @ Rd[:, 0]); rho = float(np.linalg.norm(rel - a * Rd[:, 0]))
        return a, rho, c


# =====================================================================================
# Virtual 6-axis wrist F/T sensor (ATI Axia80 noise model)
# =====================================================================================
class VirtualFT:
    def __init__(self, sim, p: Params, rng):
        self.p, self.rng = p, rng
        self.site = sim.m.site("ft_sensor").id
        self.period = 1.0 / p.sensor_rate_hz
        self.t_last = -1e9
        self.reading = np.zeros(6)        # sensor frame [Fx Fy Fz Tx Ty Tz], wrench ON the tool from outside
        self.true = np.zeros(6)

    def update(self, t, d, contacts, latched_load=None):
        if t - self.t_last < self.period - 1e-12:
            return self.reading
        self.t_last = t
        s = d.site_xpos[self.site]; R = d.site_xmat[self.site].reshape(3, 3)
        F = np.zeros(3); T = np.zeros(3)
        for c in contacts:
            F += c["f"]; T += np.cross(c["point"] - s, c["f"])
        if latched_load is not None:                  # (force on probe, moment about target COM, COM)
            fl, ml, com = latched_load
            F += fl; T += ml + np.cross(com - s, fl)
        self.true = np.r_[R.T @ F, R.T @ T]
        drift = self.p.sensor_drift_force / 60.0 * t
        noise = np.r_[self.rng.normal(0, self.p.sensor_noise_force, 3) + drift,
                      self.rng.normal(0, self.p.sensor_noise_torque, 3)]
        self.reading = self.true + noise
        return self.reading

    def world_wrench_at(self, d, point):
        """Sensor reading as a world-frame wrench about 'point' (for the controller)."""
        s = d.site_xpos[self.site]; R = d.site_xmat[self.site].reshape(3, 3)
        F = R @ self.reading[:3]; T = R @ self.reading[3:]
        return F, T + np.cross(s - point, F)


# =====================================================================================
# Controller — exact free-floating reduced dynamics (generalized Jacobian)
# =====================================================================================
class ImpedanceController:
    def __init__(self, sim, p: Params):
        self.p = p
        # Controller's OWN model (optionally wrong masses)
        self.m = mujoco.MjModel.from_xml_string(sim.xml)
        if p.model_mass_error:
            for b in range(self.m.nbody):
                self.m.body_mass[b] *= (1 + p.model_mass_error)
                self.m.body_inertia[b] *= (1 + p.model_mass_error)
        self.d = mujoco.MjData(self.m)
        self.nc = 9                                  # chaser dofs: 6 base + 3 joints
        self.tip = self.m.site("probe_tip").id
        self.l3 = self.m.body("link3").id
        self.M = np.zeros((self.m.nv, self.m.nv))
        self.jp = np.zeros((3, self.m.nv)); self.jr = np.zeros((3, self.m.nv))
        self.J_prev = None
        self.F_filt = np.zeros(3)
        self.x_d = None
        self.K = np.array(p.K, float); self.D = np.array(p.D, float); self.Md = np.array(p.Md, float)
        self.design = {}

    def sync(self, sim):
        self.d.qpos[:] = sim.d.qpos; self.d.qvel[:] = sim.d.qvel
        self.d.eq_active[:] = sim.d.eq_active
        mujoco.mj_forward(self.m, self.d)

    def task(self):
        """x = [x, z, pitch] of the probe tip (world), J (3 x nv)."""
        d = self.d
        mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.tip)
        J = np.vstack([self.jp[0], self.jp[2], self.jr[1]])
        R = d.site_xmat[self.tip].reshape(3, 3)
        pitch = math.atan2(-R[2, 0], R[0, 0])        # rotation of link3 x-axis about world y
        x = np.array([d.site_xpos[self.tip][0], d.site_xpos[self.tip][2], pitch])
        return x, J

    def reduced(self):
        m, d = self.m, self.d
        mujoco.mj_fullM(m, d, self.M)
        H = self.M[:self.nc, :self.nc]
        Hb, Hbm, Hm = H[:6, :6], H[:6, 6:9], H[6:9, 6:9]
        Hb_inv = np.linalg.inv(Hb)
        c = (d.qfrc_bias - d.qfrc_passive)[:self.nc]
        return Hb_inv, Hbm, Hm, c

    def task_inertia(self):
        Hb_inv, Hbm, Hm, c = self.reduced()
        _, J = self.task()
        Jc = J[:, :self.nc]
        Jb, Jm = Jc[:, :6], Jc[:, 6:9]
        Hs = Hm - Hbm.T @ Hb_inv @ Hbm
        Js = Jm - Jb @ Hb_inv @ Hbm
        return np.linalg.inv(Js @ np.linalg.inv(Hs) @ Js.T)

    def design_gains(self, sim):
        """Gains from the docking specs (see module docstring)."""
        p = self.p
        self.sync(sim)
        m_c = float(sum(sim.m.body_mass[b] for b in range(sim.m.nbody) if b not in (0, sim.m.body("target").id)))
        m_t = p.target_mass
        m_red = m_t * m_c / (m_t + m_c)
        Lam = self.task_inertia()
        v_design = max(p.design_max_velocity, p.approach_velocity)   # never design below the actual speed
        if p.gains == "auto":
            Kx = m_red * (v_design / p.design_stroke) ** 2
            Kz = p.lateral_stiffness_ratio * Kx
            Kth = Kx * p.pitch_lever ** 2
            Dx = 2 * p.design_zeta * math.sqrt(Kx * m_red)
            Dz = 2 * p.design_zeta * math.sqrt(Kz * m_red)
            I_th = float(1.0 / np.linalg.inv(Lam)[2, 2])
            Dth = 2 * p.design_zeta * math.sqrt(Kth * max(I_th, 0.05) * (1 + m_t / m_c))
            self.K = np.array([Kx, Kz, Kth]); self.D = np.array([Dx, Dz, Dth])
        Lam_i = np.linalg.inv(Lam)
        natural = np.array([1.0 / Lam_i[0, 0], 1.0 / Lam_i[1, 1], 1.0 / Lam_i[2, 2]])
        if p.impedance_inertia == "natural":
            self.Md = natural
        F_peak = v_design * math.sqrt(self.K[0] * m_red)
        k_c = p.contact_k
        Lam_inv = np.linalg.inv(Lam)
        lam_x = float(1.0 / Lam_inv[0, 0])            # effective EE mass along x (other task axes free)
        m_imp = lam_x * m_t / (lam_x + m_t)
        self.design = dict(chaser_mass=m_c, target_mass=m_t, reduced_mass=m_red,
                           ee_apparent_inertia_x=lam_x, ee_effective_inertia_xz_pitch=natural.tolist(),
                           impedance_Md=self.Md.tolist(), K=self.K.tolist(), D=self.D.tolist(),
                           predicted_peak_force_spring_phase_N=F_peak,
                           design_velocity=v_design,
                           predicted_stroke_m=v_design * math.sqrt(m_red / self.K[0]),
                           predicted_impact_force_at_socket_N=p.approach_velocity * math.sqrt(k_c * m_imp),
                           note="impact spike at the socket is set by contact stiffness and the EE's real "
                                "inertia (too fast for any controller); the spring phase by K, D and masses")
        return self.design

    def _base_pitch(self):
        R = self.d.xmat[self.m.body("chaser_base").id].reshape(3, 3)
        return math.atan2(-R[2, 0], R[0, 0])

    def compute(self, sim, wrench_world_at_tip, Qb):
        """Joint torques for a BASE-RELATIVE task: the desired EE pose is fixed in the chaser-base frame.
        (An inertial set-point would fight the stack's conserved momentum after capture.)
        Relative EE velocity (world axes) = Jm qd_m  (joint columns of the EE Jacobian)."""
        p = self.p
        self.sync(sim)
        x, J = self.task()
        b = self.m.body("chaser_base").id
        pb = self.d.xpos[b]; Rb = self.d.xmat[b].reshape(3, 3)
        if self.x_d is None:                          # desired pose stored in the base frame
            self.rel_pos = Rb.T @ (np.array([x[0], self.d.site_xpos[self.tip][1], x[1]]) - pb)
            self.rel_pitch = x[2] - self._base_pitch()
        pd = pb + Rb @ self.rel_pos
        self.x_d = np.array([pd[0], pd[2], self._base_pitch() + self.rel_pitch])
        Hb_inv, Hbm, Hm, c = self.reduced()
        Jc = J[:, :self.nc]; Jb, Jm = Jc[:, :6], Jc[:, 6:9]
        qdm = self.d.qvel[6:self.nc]
        xdot_rel = Jm @ qdm                            # EE velocity relative to the base
        xdot = Jc @ self.d.qvel[:self.nc]
        e = self.x_d - x
        e[2] = (e[2] + math.pi) % (2 * math.pi) - math.pi
        self.last_e = e
        if p.controller_mode == "none":
            return np.zeros(3), x, xdot
        if p.controller_mode == "compliance":
            # passive joint-space spring-damper (potential depends on joint angles only) -> stable for any masses
            tau = Jm.T @ (self.K * e - self.D * xdot_rel)
        else:  # impedance with force feedback (inertia shaping), exact reduced dynamics
            cb, cm = c[:6], c[6:9]
            Hs = Hm - Hbm.T @ Hb_inv @ Hbm             # generalized inertia
            Js = Jm - Jb @ Hb_inv @ Hbm                # generalized Jacobian
            cs = cm - Hbm.T @ Hb_inv @ (cb - Qb)
            F, T = wrench_world_at_tip
            Fm = np.array([F[0], F[2], T[1]])
            a = math.exp(-2 * math.pi * p.force_filter_hz / p.control_hz)
            self.F_filt = a * self.F_filt + (1 - a) * Fm
            Fe = self.F_filt
            Jdq = np.zeros(3) if self.J_prev is None else ((Jm - self.J_prev) * p.control_hz) @ qdm
            xdd_d = (Fe + self.K * e - self.D * xdot_rel) / self.Md
            qdd = np.linalg.solve(Jm.T @ Jm + 1e-8 * np.eye(3), Jm.T @ (xdd_d - Jdq))
            tau = Hs @ qdd + cs - Js.T @ Fe
            self.J_prev = Jm.copy()
        return np.clip(tau, -np.array(p.tau_limits), np.array(p.tau_limits)), x, xdot


# =====================================================================================
# Simulation (truth) + scenario + capture + metrics
# =====================================================================================
class DockingSim:
    def __init__(self, p: Params, sensor_input=None):
        self.p = p
        self.rng = np.random.default_rng(p.seed)
        self.xml = build_mjcf(p)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qids = [m.joint(f"joint{i}").qposadr[0] for i in (1, 2, 3)]
        self.vids = [m.joint(f"joint{i}").dofadr[0] for i in (1, 2, 3)]
        self.b_base = m.body("chaser_base").id; self.b_target = m.body("target").id; self.b_l3 = m.body("link3").id
        self.tq = m.joint("target_free").qposadr[0]; self.tv = m.joint("target_free").dofadr[0]
        self.eq = m.equality("dock_latch").id
        self.contact = DrogueContact(self, p)
        self.ft = VirtualFT(self, p, self.rng)
        self.sensor_input = sensor_input          # callable -> world force on target (HIL mode)
        self.qfrc_contact = np.zeros(m.nv); self.qfrc_thr = np.zeros(m.nv)
        self.captured = False; self.capture_time = None; self.capture_speed = None
        self.seat_speed = None; self.capture_refused = False
        self.drift_started = False; self.drift_time = None; self.reacquired = False; self.thr_state = "off"
        self.contacts = []
        self.log = []
        self.resets = 0
        self.hil_push = 0.0
        self._setup_scenario()
        self.ctrl = ImpedanceController(self, p)
        self.design = self.ctrl.design_gains(self)
        self.base_pose0 = (self.d.xpos[self.b_base].copy(), self.d.xquat[self.b_base].copy())
        self.base_com0 = self.d.xipos[self.b_base].copy()
        self.tau = np.zeros(3)
        self.n_sub = max(1, int(round(1.0 / (p.control_hz * p.physics_dt))))
        self.stats = dict(peak_contact_N=0.0, peak_sensor_N=0.0, peak_tau=[0.0, 0.0, 0.0], tau_saturated=False,
                          max_ee_deflection_m=0.0, max_base_disp_m=0.0, max_base_rot_deg=0.0,
                          max_thruster_N=0.0, thruster_impulse_Ns=0.0, rebound=False)
        self.p_lin0 = self.linear_momentum()
        self.target_start = self.d.xipos[self.b_target].copy()

    def reset_scene(self, reason=""):
        """Put chaser and target back to the start (simulation time keeps running)."""
        t = float(self.d.time)
        self.d.eq_active[self.eq] = 0
        self._setup_scenario()
        self.d.time = t
        self.captured = False; self.capture_time = None; self.capture_speed = None
        self.seat_speed = None; self.capture_refused = False
        self.drift_started = False; self.drift_time = None; self.reacquired = False
        self.contacts = []; self.contact.v_in.clear()
        self.ctrl.x_d = None; self.ctrl.J_prev = None; self.ctrl.F_filt[:] = 0; self.ctrl.last_e = None
        self.base_pose0 = (self.d.xpos[self.b_base].copy(), self.d.xquat[self.b_base].copy())
        self.base_com0 = self.d.xipos[self.b_base].copy()
        self.target_start = self.d.xipos[self.b_target].copy()
        self.ft.reading[:] = 0; self.ft.true[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.resets += 1
        print(f"scene reset #{self.resets} at t={t:.1f} s {reason}", flush=True)

    # ---- scenario: target drifting toward the chaser with offset / misalignment ----
    def _setup_scenario(self):
        p, m, d = self.p, self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.qids] = p.q0
        d.qpos[self.tq:self.tq + 3] = [10, 0, 1]
        mujoco.mj_forward(m, d)
        tip = d.site_xpos[m.site("probe_tip").id].copy()
        axis = d.xmat[self.b_l3].reshape(3, 3)[:, 0].copy()
        Rt = Rot.from_rotvec([0, math.radians(p.misalignment_deg), 0]) * Rot.from_matrix(
            np.column_stack([axis, [0, 1, 0], np.cross(axis, [0, 1, 0])]))
        R = Rt.as_matrix()
        mouth_local = self.m.site_pos[m.site("drogue_mouth").id]
        mouth_world = tip + axis * (p.initial_gap + p.probe_tip_radius) + np.array([0, 0, p.lateral_offset])
        d.qpos[self.tq:self.tq + 3] = mouth_world - R @ mouth_local
        q = Rt.as_quat(); d.qpos[self.tq + 3:self.tq + 7] = [q[3], q[0], q[1], q[2]]
        d.qvel[self.tv:self.tv + 3] = -p.approach_velocity * axis
        mujoco.mj_forward(m, d)
        self.axis0 = axis

    def linear_momentum(self):
        """Total linear momentum of chaser + target (conserved in 'free' base mode)."""
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_subtreeVel(self.m, self.d)
        return self.m.body_subtreemass[0] * self.d.subtree_linvel[0].copy()

    def base_com(self):
        """Base centre-of-mass position and velocity (world)."""
        jac = np.zeros((3, self.m.nv))
        mujoco.mj_jacBodyCom(self.m, self.d, jac, None, self.b_base)
        return self.d.xipos[self.b_base].copy(), jac @ self.d.qvel

    def _thruster_state(self):
        """'off' (free base), 'on', or 'free drift' (capture sequence)."""
        p, d = self.p, self.d
        if p.base_mode == "free":
            return "off"
        if p.base_mode == "hold":
            return "on"
        # capture sequence
        if self.capture_refused and not self.captured:
            # ABORT: the latch refused (too fast) -> thrusters back on to stop the chaser where it is
            if not self.reacquired:
                self.base_com0 = self.d.xipos[self.b_base].copy()
                self.base_pose0 = (self.d.xpos[self.b_base].copy(), self.d.xquat[self.b_base].copy())
                self.reacquired = True
            return "on"
        if self.captured:
            if d.time - self.capture_time < p.rigidize_delay:
                return "free drift"
            if not self.reacquired:
                # stabilise the stack WHERE IT IS (null rates), not drag it back to the start point
                self.base_com0 = self.d.xipos[self.b_base].copy()
                self.base_pose0 = (self.d.xpos[self.b_base].copy(), self.d.xquat[self.b_base].copy())
                self.reacquired = True
            return "on"
        if not self.drift_started:
            a, _, _ = self.contact.tip_state(self.m, d)
            if a > -p.freedrift_distance or self.contacts:
                self.drift_started = True
                self.drift_time = float(d.time)
        return "free drift" if self.drift_started else "on"

    def _thrusters(self):
        p, m, d = self.p, self.m, self.d
        self.qfrc_thr[:] = 0
        self.thr_state = self._thruster_state()
        if self.thr_state != "on":
            return np.zeros(6)
        pos0, quat0 = self.base_com0, self.base_pose0[1]
        pos, v = self.base_com()                       # control the base CENTRE OF MASS (frame origin is 1 m away)
        w = d.qvel[3:6]
        # Gains scale with what the thrusters must move: the base's translational/rotational inertia
        # (incl. the arm, from the mass matrix) plus, after capture, the latched target.
        if not hasattr(self, "_Mfull"):
            self._Mfull = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, self._Mfull)
        m_eff = float(np.mean(np.diag(self._Mfull)[0:3]))
        Rcur = Rot.from_quat(d.xquat[self.b_base][[1, 2, 3, 0]]); R0 = Rot.from_quat(quat0[[1, 2, 3, 0]])
        Rb = Rcur.as_matrix()
        I_eff = Rb @ np.diag(np.diag(self._Mfull)[3:6]) @ Rb.T          # body-frame diagonal -> world
        if self.captured:
            # Translation: the target's momentum must be removed by the thrusters -> include its mass
            # (stable: kd*dt/m_base ~ 0.02). Rotation: NOT its inertia — the target hangs on the arm's soft
            # impedance, so its inertia is not rigidly on the base; adding it over-gains the base ~400x
            # (discrete instability / torque chatter at 500 Hz).
            m_eff += m.body_mass[self.b_target]
        wn, z = p.thruster_bandwidth, p.thruster_zeta
        F = m_eff * (wn ** 2 * (pos0 - pos) - 2 * z * wn * v)
        rot_err = (R0 * Rcur.inv()).as_rotvec()
        w_world = Rb @ w
        T = I_eff @ (wn ** 2 * rot_err - 2 * z * wn * w_world)
        F = np.clip(F, -p.thruster_force_max, p.thruster_force_max)
        T = np.clip(T, -p.thruster_torque_max, p.thruster_torque_max)
        mujoco.mj_applyFT(m, d, F, T, d.xipos[self.b_base], self.b_base, self.qfrc_thr)
        self.last_thrust = (F.copy(), T.copy())
        self.stats["max_thruster_N"] = max(self.stats["max_thruster_N"], float(np.max(np.abs(F))))
        self.stats["thruster_impulse_Ns"] += float(np.sum(np.abs(F))) / p.control_hz
        return self.qfrc_thr[:6].copy()

    def _latch_load(self, ext):
        """Wrench the latched target exerts on the probe = -(m a, I wdot + w x I w) of the target
        minus any other external force on the target (HIL input)."""
        m, d = self.m, self.d
        b = self.b_target
        a_lin = d.qacc[self.tv:self.tv + 3]
        Rb = d.xmat[b].reshape(3, 3)
        w = Rb @ d.qvel[self.tv + 3:self.tv + 6]; wd = Rb @ d.qacc[self.tv + 3:self.tv + 6]
        Ri = d.ximat[b].reshape(3, 3); I = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
        F_t = m.body_mass[b] * a_lin
        M_t = I @ wd + np.cross(w, I @ w)
        f_ext = np.zeros(3)
        if self.sensor_input is not None:
            fw = self.sensor_input()
            if fw is not None:
                f_ext = np.asarray(fw, float) * self.p.sensor_force_scale
        F_weld_on_target = F_t - f_ext
        return -F_weld_on_target, -M_t, d.xipos[b].copy()

    def _check_capture(self):
        p = self.p
        if self.captured:
            return
        # Latch logic (probe-drogue): the tip must SEAT on the socket bottom (physical contact, computed by
        # the contact law). The impact speed at first seating must be within the mechanism limit; the latch
        # then closes when the relative motion has been arrested (max compression), so the weld itself
        # adds no artificial impulse.
        a, rho, _ = self.contact.tip_state(self.m, self.d)
        seated = any(c["sphere"] == 0 and c["surface"] == "bottom" for c in self.contacts)
        jac1 = np.zeros((3, self.m.nv)); jac2 = np.zeros((3, self.m.nv))
        pt = self.d.site_xpos[self.m.site("probe_tip").id]
        mujoco.mj_jac(self.m, self.d, jac1, None, pt, self.b_l3)
        mujoco.mj_jac(self.m, self.d, jac2, None, pt, self.b_target)
        vrel_vec = (jac1 - jac2) @ self.d.qvel
        vrel = float(np.linalg.norm(vrel_vec))
        if seated and self.seat_speed is None:
            self.seat_speed = vrel                       # impact speed at first seating
        if not seated:
            return
        if self.seat_speed > p.capture_max_speed:
            self.capture_refused = True                  # too fast for the mechanism: no latch
            return
        if rho <= p.capture_max_radial and vrel <= p.latch_close_speed:
            if True:
                # weld with the CURRENT relative pose (position and orientation of target in link3 frame)
                R1 = self.d.xmat[self.b_l3].reshape(3, 3); p1 = self.d.xpos[self.b_l3]
                p2 = self.d.xpos[self.b_target]
                q1 = self.d.xquat[self.b_l3]; q2 = self.d.xquat[self.b_target]
                relq = np.zeros(4); q1c = np.zeros(4)
                mujoco.mju_negQuat(q1c, q1); mujoco.mju_mulQuat(relq, q1c, q2)
                self.m.eq_data[self.eq, 0:3] = 0.0
                self.m.eq_data[self.eq, 3:6] = R1.T @ (p2 - p1)
                self.m.eq_data[self.eq, 6:10] = relq
                self.m.eq_data[self.eq, 10] = 1.0
                self.d.eq_active[self.eq] = 1
                self.captured = True; self.capture_time = float(self.d.time); self.capture_speed = self.seat_speed

    def step_control(self):
        """One control period: sensor, controller, then n_sub physics substeps."""
        p, m, d = self.p, self.m, self.d
        Qb = self._thrusters()
        tip = d.site_xpos[m.site("probe_tip").id].copy()
        self.tau, x, xdot = self.ctrl.compute(self, self.ft.world_wrench_at(d, tip), Qb)
        for _ in range(self.n_sub):
            self.qfrc_contact[:] = 0
            if not self.captured:
                self.contacts = self.contact.compute(m, d, self.qfrc_contact)
            else:
                self.contacts = []
            ext = np.zeros(m.nv)
            if self.sensor_input is not None:
                fw = self.sensor_input()
                if fw is not None:
                    mujoco.mj_applyFT(m, d, np.asarray(fw, float) * p.sensor_force_scale, np.zeros(3),
                                      d.xipos[self.b_target], self.b_target, ext)
            d.qfrc_applied[:] = self.qfrc_contact + self.qfrc_thr + ext
            d.ctrl[:] = self.tau
            mujoco.mj_step(m, d)
            self.ft.update(d.time, d, self.contacts, self._latch_load(ext) if self.captured else None)
            self._check_capture()
        self._record(x, xdot)

    def _record(self, x, xdot):
        d, s = self.d, self.stats
        Fn = sum(c["Fn"] for c in self.contacts)
        Fs = float(np.linalg.norm(self.ft.true[:3]))
        s["peak_contact_N"] = max(s["peak_contact_N"], Fn)
        s["peak_sensor_N"] = max(s["peak_sensor_N"], Fs)
        s["peak_tau"] = [max(a, abs(b)) for a, b in zip(s["peak_tau"], self.tau)]
        s["tau_saturated"] |= bool(np.any(np.abs(self.tau) >= np.array(self.p.tau_limits) - 1e-9))
        dev = float(np.linalg.norm(self.ctrl.last_e[:2])) if getattr(self.ctrl, "last_e", None) is not None else 0.0
        s["max_ee_deflection_m"] = max(s["max_ee_deflection_m"], dev)
        bd = float(np.linalg.norm(d.xipos[self.b_base] - self.base_com0))
        s["max_base_disp_m"] = max(s["max_base_disp_m"], bd)
        Rcur = Rot.from_quat(d.xquat[self.b_base][[1, 2, 3, 0]]); R0 = Rot.from_quat(self.base_pose0[1][[1, 2, 3, 0]])
        s["max_base_rot_deg"] = max(s["max_base_rot_deg"], math.degrees((R0.inv() * Rcur).magnitude()))
        a, rho, _ = self.contact.tip_state(self.m, d)
        vt = d.qvel[self.tv:self.tv + 3]
        self.n_rec = getattr(self, "n_rec", 0) + 1
        if self.n_rec % 5:                            # log at 100 Hz (stats above use every control step)
            return
        e = self.ctrl.last_e if getattr(self.ctrl, "last_e", None) is not None else np.zeros(3)
        sp = self.speeds()
        self.log.append([d.time, a, rho, Fn, *self.ft.reading, *self.ft.true[:3], *x, *xdot, *(-e), *self.tau,
                         *d.xpos[self.b_base], bd, float(vt @ self.axis0), int(self.captured),
                         sp["target"], sp["base"], sp["ee"], sp["closing"]])

    def speeds(self):
        """Speeds to monitor [m/s]: target, chaser base, EE (probe tip), probe-target closing speed."""
        m, d = self.m, self.d
        pt = d.site_xpos[m.site("probe_tip").id]
        j1 = np.zeros((3, m.nv)); j2 = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, j1, None, pt, self.b_l3)
        mujoco.mj_jac(m, d, j2, None, pt, self.b_target)
        v_tip = j1 @ d.qvel; v_tgt_pt = j2 @ d.qvel
        Rd = d.site_xmat[m.site("drogue_mouth").id].reshape(3, 3)
        closing = float((v_tip - v_tgt_pt) @ Rd[:, 0])      # + = probe moving into the drogue
        return dict(target=float(np.linalg.norm(d.qvel[self.tv:self.tv + 3])),
                    base=float(np.linalg.norm(self.base_com()[1])),
                    ee=float(np.linalg.norm(v_tip)),
                    closing=closing,
                    relative=float(np.linalg.norm(v_tip - v_tgt_pt)))

    def summary(self):
        s = dict(self.stats)
        a, rho, _ = self.contact.tip_state(self.m, self.d)
        rel_axial_v = float(self.d.qvel[self.tv:self.tv + 3] @ self.axis0)
        s["rebound"] = (not self.captured) and a < 0.0 and rel_axial_v > 0
        s.update(captured=self.captured, capture_time_s=self.capture_time, capture_rel_speed=self.capture_speed,
                 seat_impact_speed=self.seat_speed, capture_refused_too_fast=self.capture_refused,
                 free_drift_start_s=self.drift_time,
                 final_tip_depth_m=a, final_tip_radial_m=rho,
                 linear_momentum_drift_Ns=float(np.linalg.norm(self.linear_momentum() - self.p_lin0)),
                 linear_momentum_initial_Ns=float(np.linalg.norm(self.p_lin0)))
        return s


LOG_COLS = (["t", "tip_depth_m", "tip_radial_m", "contact_normal_N"]
            + [f"ft_{a}" for a in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")] + ["ft_true_Fx", "ft_true_Fy", "ft_true_Fz"]
            + ["ee_x", "ee_z", "ee_pitch", "ee_vx", "ee_vz", "ee_wpitch",
               "ee_defl_x", "ee_defl_z", "ee_defl_pitch", "tau1", "tau2", "tau3",
               "base_x", "base_y", "base_z", "base_disp", "target_axial_vel", "captured",
               "speed_target", "speed_base", "speed_ee", "speed_closing"])


# =====================================================================================
# Running, saving, plotting
# =====================================================================================
def run(p: Params, viewer=False, out=None, realtime=False, sensor_input=None, on_step=None, should_stop=None):
    """duration > 0: stop after that much simulated time (the viewer then stays open until closed).
    duration <= 0: run until the viewer is closed or Ctrl+C. Results are saved in every case."""
    sim = DockingSim(p, sensor_input=sensor_input)
    if p.duration <= 0 and not viewer and on_step is None:
        raise SystemExit("duration <= 0 (run until quit) needs the viewer or ROS; use --set duration=8 for headless runs")
    n_ctrl = int(round(p.duration * p.control_hz)) if p.duration > 0 else None
    view = None
    if viewer:
        import mujoco.viewer
        view = mujoco.viewer.launch_passive(sim.m, sim.d, show_left_ui=False, show_right_ui=False)
        view.cam.lookat[:] = sim.d.site_xpos[sim.m.site("probe_tip").id]; view.cam.distance = 1.6
        view.cam.azimuth = 90; view.cam.elevation = -10

    def overlay(extra=""):
        s = sim.stats; a, rho, _ = sim.contact.tip_state(sim.m, sim.d)
        txt = (f"mode {p.controller_mode} | base {p.base_mode} | thrusters {sim.thr_state.upper()} | t {sim.d.time:6.2f} s{extra}\n"
               + ("CAPTURED" if sim.captured else
                  (f"LATCH REFUSED: seated at {sim.seat_speed*1e3:.0f} mm/s > {p.capture_max_speed*1e3:.0f} mm/s (too fast)"
                   if sim.capture_refused else "approach/contact"))
               + f"  tip depth {a*1e3:6.1f} mm  offset {rho*1e3:5.1f} mm\n"
               f"F/T sensor |F| {np.linalg.norm(sim.ft.reading[:3]):7.2f} N   peak {s['peak_sensor_N']:7.1f} N\n"
               f"EE deflection {s['max_ee_deflection_m']*1e3:6.1f} mm   base moved {np.linalg.norm(sim.d.xipos[sim.b_base] - sim.base_com0)*1e3:6.1f} mm\n"
               + (lambda v: f"SPEED [mm/s]  target {v['target']*1e3:6.1f}  closing {v['closing']*1e3:6.1f}  "
                            f"base {v['base']*1e3:6.1f}  EE {v['ee']*1e3:6.1f}\n")(sim.speeds())
               + (f"HIL push {sim.hil_push:6.2f} N (>{p.sensor_deadband:g} N counts) | dock needs closing <= "
                  f"{p.capture_max_speed*1e3:.0f} mm/s - push GENTLY | resets {sim.resets}\n"
                  if p.drive_mode == "sensor" else "")
               + f"close this window (or Ctrl+C) to stop - results are saved")
        view.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, txt, ""))
        view.sync()

    t_wall = time.time()
    k = 0
    try:
        while n_ctrl is None or k < n_ctrl:
            if should_stop is not None and should_stop():
                print("stop requested (Ctrl+C) - saving", flush=True)
                break
            sim.step_control()
            k += 1
            if on_step is not None:
                on_step(sim)
            if view is not None:
                if not view.is_running():
                    break
                if k % 10 == 0:
                    overlay()
            if realtime or view is not None:
                ahead = sim.d.time - (time.time() - t_wall)
                if ahead > 0:
                    time.sleep(ahead)
        # finished a fixed duration: keep the final scene on screen until the window is closed
        if view is not None and view.is_running() and n_ctrl is not None:
            overlay("  (FINISHED)")
            while view.is_running() and not (should_stop is not None and should_stop()):
                view.sync(); time.sleep(0.05)
    except KeyboardInterrupt:
        print("stopped by Ctrl+C", flush=True)
    res = dict(params=asdict(p), design=sim.design, summary=sim.summary())
    if out is not None:
        save(sim, res, out)
    return sim, res


def save(sim, res, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "model.xml").write_text(sim.xml)
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(LOG_COLS)
        for r in sim.log:
            w.writerow([f"{v:.6g}" for v in r])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        L = np.array(sim.log); t = L[:, 0]; c = {n: i for i, n in enumerate(LOG_COLS)}
        fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
        ax[0, 0].plot(t, L[:, c["contact_normal_N"]], "k", label="contact normal (truth)")
        ax[0, 0].plot(t, np.linalg.norm(L[:, [c["ft_Fx"], c["ft_Fy"], c["ft_Fz"]]], axis=1), "g", lw=.6, label="|F| wrist sensor (noisy)")
        ax[0, 0].set_ylabel("force [N]"); ax[0, 0].legend()
        ax[0, 1].plot(t, L[:, c["tip_depth_m"]] * 1e3, label="tip depth in drogue")
        ax[0, 1].plot(t, L[:, c["tip_radial_m"]] * 1e3, label="tip radial offset")
        ax[0, 1].axhline((sim.contact.depth_bottom - sim.p.probe_tip_radius) * 1e3, color="r", ls="--", lw=.8, label="latch depth")
        ax[0, 1].set_ylabel("mm"); ax[0, 1].legend()
        ax[1, 0].plot(t, L[:, c["ee_defl_x"]] * 1e3, label="EE x (rel. to base)")
        ax[1, 0].plot(t, L[:, c["ee_defl_z"]] * 1e3, label="EE z (rel. to base)")
        ax[1, 0].set_ylabel("EE impedance deflection [mm]"); ax[1, 0].legend()
        for j in range(3):
            ax[1, 1].plot(t, L[:, c[f"tau{j+1}"]], label=f"tau{j+1}")
        ax[1, 1].set_ylabel("joint torque [Nm]"); ax[1, 1].legend()
        ax[2, 0].plot(t, L[:, c["base_disp"]] * 1e3); ax[2, 0].set_ylabel("base displacement [mm]")
        for nm, lab in (("speed_target", "target"), ("speed_closing", "closing (probe into drogue)"),
                        ("speed_base", "chaser base"), ("speed_ee", "EE")):
            ax[2, 1].plot(t, L[:, c[nm]] * 1e3, label=lab)
        ax[2, 1].axhline(sim.p.capture_max_speed * 1e3, color="r", ls="--", lw=.8, label="latch limit")
        ax[2, 1].set_ylabel("speed [mm/s]"); ax[2, 1].legend(fontsize=7)
        cap = res["summary"]["capture_time_s"]
        for a in ax.flat:
            a.grid(alpha=.3)
            if cap is not None:
                a.axvline(cap, color="m", lw=.8)
        ax[2, 0].set_xlabel("t [s]"); ax[2, 1].set_xlabel("t [s]")
        p = sim.p
        fig.suptitle(f"{p.controller_mode} / base {p.base_mode} | v0 {p.approach_velocity} m/s, offset {p.lateral_offset*1e3:.0f} mm, "
                     f"misalign {p.misalignment_deg}° | captured={res['summary']['captured']}")
        fig.tight_layout(); fig.savefig(out / "docking.png", dpi=110); plt.close(fig)
    except Exception as e:  # plotting must never lose the data
        print("plot failed:", e)


def sweep(base: Params, out: Path):
    """Monte Carlo-style grid: approach speed x lateral offset x misalignment x contact stiffness x model error."""
    grid = dict(approach_velocity=[0.02, 0.05, 0.10], lateral_offset=[0.0, 0.01, 0.025],
                misalignment_deg=[0.0, 5.0], contact_k=[base.contact_k * 0.5, base.contact_k * 2.0],
                model_mass_error=[-0.2, 0.2])
    keys = list(grid)
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    for vals in itertools.product(*grid.values()):
        p = Params(**{**asdict(base), **dict(zip(keys, vals))})
        # long enough to reach the socket bottom at this speed, then 4 s for capture and settling
        travel = p.initial_gap + p.drogue_funnel_depth + p.drogue_socket_depth + 0.02
        p.duration = travel / p.approach_velocity + 4.0
        _, res = run(p)
        s = res["summary"]
        rows.append({**dict(zip(keys, vals)), **{k: s[k] for k in ("captured", "capture_rel_speed", "peak_contact_N",
                    "peak_sensor_N", "max_ee_deflection_m", "max_base_disp_m", "tau_saturated", "rebound",
                    "linear_momentum_drift_Ns")}})
        print(f"{len(rows):3d} " + " ".join(f"{k}={v}" for k, v in zip(keys, vals))
              + f" -> captured={s['captured']} peak={s['peak_contact_N']:.1f}N defl={s['max_ee_deflection_m']*1e3:.0f}mm", flush=True)
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cap = [r for r in rows if r["captured"]]
    summ = dict(runs=len(rows), captured=len(cap), capture_rate=len(cap) / len(rows),
                peak_contact_N_max=max(r["peak_contact_N"] for r in rows),
                peak_contact_N_median=float(np.median([r["peak_contact_N"] for r in rows])),
                max_ee_deflection_m=max(r["max_ee_deflection_m"] for r in rows),
                any_torque_saturation=any(r["tau_saturated"] for r in rows),
                max_momentum_drift_Ns=max(r["linear_momentum_drift_Ns"] for r in rows),
                failures=[{k: r[k] for k in keys} for r in rows if not r["captured"]])
    (out / "sweep_summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "failures"}, indent=2, default=float))
    return summ


# =====================================================================================
# ROS 2 node (optional)
# =====================================================================================
def ros_main(p_overrides, args):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64, String
    from geometry_msgs.msg import WrenchStamped
    from sensor_msgs.msg import JointState

    rclpy.init(args=args)

    class ImpedanceControlNode(Node):
        def __init__(self):
            super().__init__("impedance_control")
            defaults = asdict(Params())
            for k, v in defaults.items():
                self.declare_parameter(k, list(v) if isinstance(v, tuple) else v)
            self.declare_parameter("enable_viewer", True)
            self.declare_parameter("output_dir", str(LOG_ROOT))
            self.declare_parameter("sensor_topic", "/hil/ft_tared")
            self.declare_parameter("sensor_timeout_s", 0.10)   # no F/T message for this long -> push = 0
            vals = {}
            for k, v in defaults.items():
                pv = self.get_parameter(k).value
                vals[k] = tuple(pv) if isinstance(v, tuple) else type(v)(pv)
            self.p = Params(**{**vals, **p_overrides})
            self.pub_js = self.create_publisher(JointState, "/impedance_control/joint_states", 10)
            self.pub_ft = self.create_publisher(WrenchStamped, "/impedance_control/ee_wrench", 10)
            self.pub_fc = self.create_publisher(Float64, "/impedance_control/contact_force", 10)
            self.pub_st = self.create_publisher(String, "/impedance_control/status", 10)
            self.hil_force = None
            self.bias = None
            self.t_ft = None
            self.last_fz = None
            self.n_ft = 0
            self.sensor_timeout = float(self.get_parameter("sensor_timeout_s").value)
            self.ft_stale = False
            if self.p.drive_mode == "sensor":
                topic = self.get_parameter("sensor_topic").value
                self.create_subscription(WrenchStamped, topic, self._ft_cb, 10)
                self.create_timer(3.0, lambda: self.n_ft == 0 and self.get_logger().warn(
                    f"no F/T messages on {topic} yet - start the sensor driver and ft_relay_node"))
            self.k = 0
            self.sim = None
            self.reset_request = False
            from std_srvs.srv import Trigger
            self.create_service(Trigger, "/impedance_control/reset", self._reset_srv)

        def _reset_srv(self, req, resp):
            self.reset_request = True
            resp.success = True; resp.message = "scene will be reset"
            return resp

        def _ft_cb(self, msg):
            # HIL: the real (tared) sensor pushes the TARGET along the docking axis, same convention as the
            # existing sphere_driver_node: compression (-Fz) pushes toward the chaser (world -X).
            # Drift rejection: while |Fz - bias| < deadband the bias follows the signal (time constant
            # sensor_bias_tau), so slow sensor drift never becomes a force; a real push passes in full.
            self.n_ft += 1
            fz = msg.wrench.force.z
            now = time.monotonic()
            self.last_fz = fz
            if self.bias is None:
                self.bias = fz
            dt = min(max(now - self.t_ft, 0.0), 0.05) if self.t_ft is not None else 0.0
            self.t_ft = now
            dev = fz - self.bias
            idle = abs(dev) < self.p.sensor_deadband
            tau = self.p.sensor_bias_tau if idle else self.p.sensor_bias_tau_active
            self.bias += min(dt / tau, 1.0) * dev          # real elapsed time, independent of message rate
            push = 0.0 if idle else dev
            self.hil_force = np.array([push, 0.0, 0.0])

        def _drain(self):
            """2026-11-26: handle EVERY pending ROS message now, every control step (sensor mode).
            Before, one callback was handled every 5th step: only 10 % of the 500 Hz F/T stream was used and the
            applied push was ~20 ms old (analysis/REPORT.md, Step 2). Spins until a spin brings no new F/T message
            (max 10 per step, so a backlog after a stall drains at once)."""
            for i in range(10):
                n0 = self.n_ft
                rclpy.spin_once(self, timeout_sec=0.0)
                if i >= 2 and self.n_ft == n0:            # at least 3 spins: a single empty spin can come back
                    break                                 # before DDS reports the next queued sample
            # stale guard (same 0.1 s as ft_relay_node): a stalled stream must not keep pushing the target
            if self.t_ft is not None and self.hil_force is not None:
                stale = time.monotonic() - self.t_ft > self.sensor_timeout
                if stale and not self.ft_stale:
                    self.hil_force = np.zeros(3)
                    self.get_logger().warn(f"F/T stream stale (> {self.sensor_timeout:g} s): push set to 0")
                self.ft_stale = stale

        def publish(self, sim):
            self.k += 1
            if self.p.drive_mode == "sensor":
                self._drain()
            if self.hil_force is not None:
                sim.hil_push = float(self.hil_force[0])
            reason = None
            if self.reset_request:
                self.reset_request = False; reason = "(service call)"
            elif (self.p.drive_mode == "sensor" and not sim.captured and not sim.contacts and
                  np.linalg.norm(sim.d.xipos[sim.b_target]
                                 - sim.d.site_xpos[sim.m.site("probe_tip").id]) > self.p.hil_reset_distance):
                # only when the target has really flown away from the arm (not while it is pressed against it)
                reason = f"(target > {self.p.hil_reset_distance:g} m from the probe)"
            if reason:
                sim.reset_scene(reason)
                if self.last_fz is not None:          # re-zero on the current (unloaded) reading
                    self.bias = self.last_fz; self.hil_force = np.zeros(3)
            if self.k % 5:
                return
            now = self.get_clock().now().to_msg()
            js = JointState(); js.header.stamp = now
            js.name = ["joint1", "joint2", "joint3"]
            js.position = [float(sim.d.qpos[i]) for i in sim.qids]
            js.velocity = [float(sim.d.qvel[i]) for i in sim.vids]
            js.effort = [float(t) for t in sim.tau]
            self.pub_js.publish(js)
            w = WrenchStamped(); w.header.stamp = now; w.header.frame_id = "ft_sensor"
            r = sim.ft.reading
            w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = map(float, r[:3])
            w.wrench.torque.x, w.wrench.torque.y, w.wrench.torque.z = map(float, r[3:])
            self.pub_ft.publish(w)
            self.pub_fc.publish(Float64(data=float(sum(c["Fn"] for c in sim.contacts))))
            a, rho, _ = sim.contact.tip_state(sim.m, sim.d)
            self.pub_st.publish(String(data=json.dumps(dict(t=round(sim.d.time, 3), captured=sim.captured,
                                tip_depth_mm=round(a * 1e3, 2), tip_radial_mm=round(rho * 1e3, 2),
                                speed_mm_s={k: round(v * 1e3, 2) for k, v in sim.speeds().items()},
                                thrusters=sim.thr_state, hil_push_N=round(sim.hil_push, 2), resets=sim.resets,
                                peak_contact_N=round(sim.stats["peak_contact_N"], 2)))))
            if self.p.drive_mode != "sensor":          # sensor mode: already drained every step in _drain()
                rclpy.spin_once(self, timeout_sec=0.0)

    node = ImpedanceControlNode()
    out = Path(node.get_parameter("output_dir").value).expanduser() / time.strftime("%Y%m%d_%H%M%S")
    node.get_logger().info(f"impedance_control: mode={node.p.controller_mode} base={node.p.base_mode} "
                           f"v0={node.p.approach_velocity} offset={node.p.lateral_offset} -> {out}")
    sensor_input = (lambda: node.hil_force) if node.p.drive_mode == "sensor" else None
    import signal
    stop = {"flag": False}

    def _on_signal(signum, frame):            # Ctrl+C from the terminal or from ros2 launch (SIGINT/SIGTERM)
        stop["flag"] = True
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        _, res = run(node.p, viewer=node.get_parameter("enable_viewer").value, out=out, realtime=True,
                     sensor_input=sensor_input, on_step=node.publish,
                     should_stop=lambda: stop["flag"] or not rclpy.ok())
        node.get_logger().info("design: " + json.dumps(res["design"], default=float))
        node.get_logger().info("result: " + json.dumps(res["summary"], default=float))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.stdout.flush()
    os._exit(0)          # GLFW teardown can hang under Wayland; all files are already saved


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ros", action="store_true", help="run without ROS (plain Python)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="robustness sweep (no viewer)")
    ap.add_argument("--write-model", type=Path, help="write the generated MJCF and exit")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override parameters")
    a, ros_args = ap.parse_known_args()
    overrides = {}
    defaults = asdict(Params())
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in defaults:
            raise SystemExit(f"unknown parameter {k}")
        d0 = defaults[k]
        overrides[k] = (tuple(float(x) for x in v.split(",")) if isinstance(d0, tuple)
                        else v if isinstance(d0, str) else type(d0)(v))
    if a.write_model:
        a.write_model.write_text(build_mjcf(Params(**{**defaults, **overrides})))
        print("wrote", a.write_model); return
    if not a.no_ros and not a.sweep:
        return ros_main(overrides, [sys.argv[0]] + ros_args)
    p = Params(**{**defaults, **overrides})
    out = LOG_ROOT / time.strftime("%Y%m%d_%H%M%S")
    if a.sweep:
        sweep(p, out.with_name(out.name + "_sweep")); return
    sim, res = run(p, viewer=not a.headless, out=out)
    print(json.dumps(res["design"], indent=2, default=float))
    print(json.dumps(res["summary"], indent=2, default=float))
    print("saved ->", out, flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
