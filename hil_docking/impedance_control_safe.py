#!/usr/bin/env python3
"""impedance_control_safe — impedance_control.py with the "robot floats away after a fast push" fixes.

impedance_control.py is imported as-is; only the behaviour after a too-fast
seating (latch refused) and the thruster saturation handling are replaced:

1. Thruster anti-windup: while a thruster axis is saturated (|F| = thruster_force_max) its set-point slides
   with the base, so the thrusters only BRAKE the motion and then hold where the base stopped. Before, after
   a refusal they locked onto the impact point, got shoved ~0.5 m away by the heavy target, then dragged the
   chaser back at full thrust, overshot, flung the target off (+160 mm/s) and kept the chaser swinging.
2. Latch re-arms: a refusal is no longer permanent. When the probe leaves the socket bottom the latch
   re-arms, and the next seating is judged again (<= capture_max_speed -> it can capture).
3. After a refusal the thrusters stay ON (brake + hold) until the latch closes or the scene resets.
4. Optional hand-force limit hil_force_max [N] (0 = off) and terminal warnings while pushing
   (closing speed above the latch limit, hand force above what the thrusters can resist).
5. Post-capture swing: when docked with the thrusters holding the base, the arm damping is re-designed
   for the mass the arm really carries (whole target, not the free-base reduced mass) -> zeta = 1 again.
   Before: 500 kg target swung ~80 mm/s for ~20 s after docking (zeta ~0.3).

Run (HIL, real ATI; sensor driver + ft_relay_node must be running):
  python3 impedance_control_safe.py --ros-args --params-file ../config/impedance_control.yaml \
      -p drive_mode:=sensor -p target_mass:=500.0 -p base_mode:=capture -p approach_velocity:=0.0
Without ROS:  python3 impedance_control_safe.py --no-ros --headless --set duration=8
"""
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import impedance_control as ic  # noqa: E402  (base implementation)


@dataclass
class SafeParams(ic.Params):
    hil_force_max: float = 0.0       # N; clip the hand push applied to the target (0 = no limit)
    latch_retry: bool = True         # re-arm the latch when the probe leaves the socket after a refusal
    thruster_antiwindup: bool = True # set-point slides with the base while a thruster axis is saturated
    warn_period: float = 1.0         # s (sim time) between repeated terminal warnings
    held_stack_damping: bool = True  # after capture with thrusters ON: re-scale the arm damping for the
                                     # mass it really carries (see 5. below)
    # --- 6. video / viewer (visual only, physics unchanged) ---
    start_delay_s: float = 5.0       # s; sim mode only: target waits at rest this long before it starts moving
    viewer_shadows: bool = True      # directional light with shadows on the floor
    base_rgba: str = "0.62 0.64 0.68 1"   # chaser base cube colour: silver grey (was grey 0.3, same as the floor)
    hide_base_cylinder: bool = True  # hide the red base cylinder (its 10 kg mass stays in the physics)
    thick_arm: bool = True           # draw the links as space-arm tubes with joint housings (visual only: the
                                     # original thin link boxes stay in the physics, just made invisible)
    arm_tube_rgba: str = "0.88 0.89 0.92 1"     # link tubes (white like real space arms); "" = original link colours
    arm_joint_rgba: str = "0.22 0.24 0.27 1"    # joint motor housings (dark grey)
    arm_thickness_scale: float = 0.5 # thickness of the drawn tubes/housings (1.0 = big space-arm look, 0.5 = slim)
    # --- 7. realistic chaser (2026-11-22): 2,500 kg base, 2 m cube, like MEV-1 (~2,330 kg) / ETS-VII (~2,500 kg).
    #        Overrides the original defaults (55 kg chaser, 0.5 m cube, 40/30/15 Nm, 20 N / 5 Nm thrusters). ---
    base_cube_mass: float = 990.0    # kg; + base_cyl_mass 10 kg = 1,000 kg base (user choice), chaser 1,030 kg with the arm
    base_size_m: float = 0.8         # m; edge of the base cube (user choice; 0.5 = original small cube, 2.0 = realistic 2.5 t size) (inertia follows from size + mass); arm stays on its +x face
    tau_limits: tuple = (250.0, 150.0, 100.0)   # Nm; ~100 N at the probe (sized for a 1000 kg target at <= 0.1 m/s)
    thruster_force_max: float = 50.0            # N per axis
    thruster_torque_max: float = 40.0           # Nm per axis (~50 N thrusters on a ~1 m lever of the 2 m base)

class SafeDockingSim(ic.DockingSim):
    def __init__(self, p, sensor_input=None):
        if sensor_input is not None and getattr(p, "hil_force_max", 0.0) > 0:
            raw, lim = sensor_input, p.hil_force_max

            def sensor_input():
                f = raw()
                if f is None:
                    return None
                f = np.asarray(f, float)
                n = np.linalg.norm(f)
                return f * (lim / n) if n > lim else f
        super().__init__(p, sensor_input=sensor_input)
        self._safe_reset_state()

    def _safe_reset_state(self):
        self.aborted = False          # a refusal happened in this attempt -> thrusters brake + hold
        self.n_refusals = 0
        self._was_refused = False
        self._last_warn = {}
        self.stats["latch_refusals"] = 0

    def reset_scene(self, reason=""):
        super().reset_scene(reason)
        n = self.stats.get("latch_refusals", 0)
        self._safe_reset_state()
        self.stats["latch_refusals"] = n          # keep the total over the whole session

    # ---- 6. start delay (sim mode): target held at rest for start_delay_s ---------------------
    def _setup_scenario(self):
        super()._setup_scenario()
        d, tv = self.d, self.tv
        self._v0_target = d.qvel[tv:tv + 6].copy()
        self._release_at = None
        self._released = not (self.p.drive_mode == "sim" and self.p.start_delay_s > 0
                              and np.any(self._v0_target != 0))
        if not self._released:
            d.qvel[tv:tv + 6] = 0.0
            mujoco.mj_forward(self.m, d)

    def _update_start_delay(self):
        if self._released:
            return
        d = self.d
        if self._release_at is None:
            self._release_at = float(d.time) + self.p.start_delay_s
            print(f"[t={d.time:6.2f} s] target waiting {self.p.start_delay_s:g} s before it starts moving", flush=True)
        if d.time >= self._release_at:
            d.qvel[self.tv:self.tv + 6] = self._v0_target
            mujoco.mj_forward(self.m, d)
            self._released = True
            self.p_lin0 = self.linear_momentum()      # momentum check starts from the moving target
            print(f"[t={d.time:6.2f} s] target released at {np.linalg.norm(self._v0_target[:3]) * 1e3:.0f} mm/s",
                  flush=True)

    # ---- 2. latch re-arm -------------------------------------------------------------
    def _check_capture(self):
        if self.captured:
            return
        seated = any(c["sphere"] == 0 and c["surface"] == "bottom" for c in self.contacts)
        if self.p.latch_retry and self.capture_refused and not seated:
            self.capture_refused = False          # probe left the socket bottom: judge the next seating anew
            self.seat_speed = None
        super()._check_capture()
        if self.capture_refused and not self._was_refused:
            self.aborted = True
            self.n_refusals += 1
            self.stats["latch_refusals"] += 1
            print(f"[t={self.d.time:6.2f} s] LATCH REFUSED: seated at {self.seat_speed * 1e3:.0f} mm/s "
                  f"(limit {self.p.capture_max_speed * 1e3:.0f}) - thrusters ON (brake + hold); "
                  f"push gently again to retry", flush=True)
        self._was_refused = self.capture_refused
        if self.captured:
            self.reacquired = False               # after rigidize: hold the stack where it is now
            print(f"[t={self.d.time:6.2f} s] CAPTURED at {self.capture_speed * 1e3:.0f} mm/s seating speed",
                  flush=True)

    # ---- 3. thrusters stay on after a refusal ---------------------------------------------
    def _thruster_state(self):
        if self.p.base_mode == "capture" and self.aborted and not self.captured:
            if not self.reacquired:
                self.base_com0 = self.d.xipos[self.b_base].copy()
                self.base_pose0 = (self.d.xpos[self.b_base].copy(), self.d.xquat[self.b_base].copy())
                self.reacquired = True
            return "on"
        return super()._thruster_state()

    # ---- 1. thruster anti-windup ------------------------------------------------------
    def _thrusters(self):
        Q = super()._thrusters()
        if self.p.thruster_antiwindup and self.thr_state == "on":
            F, T = self.last_thrust
            pos = self.d.xipos[self.b_base]
            sat_f = np.abs(F) >= self.p.thruster_force_max - 1e-9
            if sat_f.any():
                self.base_com0 = self.base_com0.copy()
                self.base_com0[sat_f] = pos[sat_f]          # brake only on that axis, hold where it stops
            if np.any(np.abs(T) >= self.p.thruster_torque_max - 1e-9):
                self.base_pose0 = (self.base_pose0[0], self.d.xquat[self.b_base].copy())
        return Q

    # ---- 5. post-capture damping when the thrusters hold the base -------------------------------
    # The auto gains use the reduced mass m_red = m_t m_c/(m_t+m_c) (correct for a FREE base). Once the
    # thrusters hold the base after capture, the arm spring carries the whole latched target, so
    # zeta = D / (2 sqrt(K (lambda + m_t))) drops to ~0.3 for 500 kg -> slow 20 s swing at ~80 mm/s.
    # Fix: same K, D re-designed for the carried mass -> zeta = design_zeta again (never below the design D).
    def _held_D(self):
        c, z = self.ctrl, self.p.design_zeta
        lam = np.array(c.design["ee_effective_inertia_xz_pitch"], float)
        b = self.b_target
        m_t = float(self.m.body_mass[b])
        tip = self.d.site_xpos[self.m.site("probe_tip").id]
        com = self.d.xipos[b]
        r2 = float((com[0] - tip[0]) ** 2 + (com[2] - tip[2]) ** 2)
        I_t = float(np.mean(self.m.body_inertia[b]))
        m_eff = np.array([lam[0] + m_t, lam[1] + m_t, lam[2] + I_t + m_t * r2])
        return np.maximum(2 * z * np.sqrt(c.K * m_eff), self._D_design)

    def _update_damping(self):
        if not hasattr(self, "_D_design"):
            self._D_design = self.ctrl.D.copy()
        held = self.p.held_stack_damping and self.captured and self.thr_state == "on"
        if held and not getattr(self, "_held_on", False):
            self.ctrl.D = self._held_D()
            self._held_on = True
            self.stats["held_stack_D"] = self.ctrl.D.tolist()
            print(f"[t={self.d.time:6.2f} s] docked + thrusters holding: arm damping "
                  f"{np.round(self._D_design, 1).tolist()} -> {np.round(self.ctrl.D, 1).tolist()} (zeta back to "
                  f"{self.p.design_zeta:g})", flush=True)
        elif not held and getattr(self, "_held_on", False):
            self.ctrl.D = self._D_design.copy()
            self._held_on = False

    # ---- 4. live warnings ---------------------------------------------------------------
    def _warn(self, key, msg):
        t = float(self.d.time)
        if t - self._last_warn.get(key, -1e9) >= self.p.warn_period:
            self._last_warn[key] = t
            print(f"[t={t:6.2f} s] {msg}", flush=True)

    def step_control(self):
        self._update_start_delay()
        self._update_damping()
        super().step_control()
        if self.captured:
            return
        a, _, _ = self.contact.tip_state(self.m, self.d)
        closing = self.speeds()["closing"]
        if closing > self.p.capture_max_speed and a > -0.15:
            self._warn("fast", f"TOO FAST: closing {closing * 1e3:.0f} mm/s > latch limit "
                               f"{self.p.capture_max_speed * 1e3:.0f} mm/s - the latch will refuse")
        if self.sensor_input is not None:
            f = self.sensor_input()
            if f is not None and np.linalg.norm(f) > self.p.thruster_force_max and (self.contacts or self.aborted):
                self._warn("hand", f"hand push {np.linalg.norm(f):.0f} N > thrusters {self.p.thruster_force_max:g} N "
                                   f"- the whole system will be pushed away; let go")


# ---- 6. viewer look: shadows + base colour (only the generated XML's visual attributes) ----
_build_mjcf_orig = ic.build_mjcf


def build_mjcf_video(p):
    xml = _build_mjcf_orig(p)
    rep = {}
    # base cube: size (2 m default) and colour. The original 0.5 m cube is centred at x=-0.22, so its +x face is
    # at x=+0.03 next to joint 1; a bigger cube keeps that face where it is and grows backward (-x), centred on
    # the joint height, so the arm geometry and joint positions are unchanged.
    m_cube = re.search(r'<geom name="base_cube" type="box" size="0.25 0.25 0.25" pos="-0.22 0 1.025" '
                       r'mass="([^"]+)" rgba="([^"]+)"/>', xml)
    if m_cube is None:
        print("[video] could not resize/recolour the base cube (model text differs)", flush=True)
    else:
        h = 0.5 * float(getattr(p, "base_size_m", 0.5))
        rgba = getattr(p, "base_rgba", "") or m_cube.group(2)
        xml = xml.replace(m_cube.group(0),
                          f'<geom name="base_cube" type="box" size="{h:.4f} {h:.4f} {h:.4f}" pos="{0.03 - h:.4f} 0 1.025" '
                          f'mass="{m_cube.group(1)}" rgba="{rgba}"/>')
    if getattr(p, "thick_arm", False):
        # Visual-only parts: mass="0" and no collisions, so masses, inertias and contacts are exactly as before.
        # The original link boxes keep their mass/inertia/collision but get alpha 0 (not drawn).
        vis = 'contype="0" conaffinity="0" mass="0"'
        jr = getattr(p, "arm_joint_rgba", "0.22 0.24 0.27 1")
        # (link geom, tube from-x, to-x, tube radius, housing radius, housing half-width)
        spec = {"l1": (0.10, 0.80, 0.055, 0.085, 0.075), "l2": (0.10, 0.80, 0.050, 0.080, 0.070),
                "l3": (0.09, 0.74, 0.042, 0.070, 0.062)}
        ks = float(getattr(p, "arm_thickness_scale", 1.0))
        nxt = {"l1": "l2", "l2": "l3", "l3": None}
        for name, (x0, x1, r, rh, wh) in spec.items():
            r, rh, wh = r * ks, rh * ks, wh * ks
            x0 = 0.8 * rh                                    # tube starts at this joint's housing ...
            if nxt[name]:                                    # ... and ends at the next joint's housing (0.90 m)
                x1 = 0.90 - 0.8 * spec[nxt[name]][3] * ks
            m_l = re.search(rf'<geom name="{name}" type="box" ([^>]*?)rgba="([^"]+)"/>', xml)
            if m_l is None:
                print(f"[video] could not thicken link {name} (model text differs)", flush=True)
                continue
            tr = getattr(p, "arm_tube_rgba", "") or m_l.group(2)
            hidden = m_l.group(0).replace(f'rgba="{m_l.group(2)}"', f'rgba="{m_l.group(2).rsplit(" ", 1)[0]} 0"')
            new = (hidden
                   + f'\n          <geom name="{name}_tube" type="cylinder" fromto="{x0} 0 0.02 {x1} 0 0.02" size="{r}" '
                     f'rgba="{tr}" {vis}/>'
                   + f'\n          <geom name="{name}_joint" type="cylinder" fromto="0 {-wh} 0 0 {wh} 0" size="{rh}" '
                     f'rgba="{jr}" {vis}/>'
                   + f'\n          <geom name="{name}_flange_a" type="cylinder" fromto="{x0 - 0.012} 0 0.02 {x0} 0 0.02" '
                     f'size="{r + 0.012}" rgba="{jr}" {vis}/>'
                   + f'\n          <geom name="{name}_flange_b" type="cylinder" fromto="{x1} 0 0.02 {x1 + 0.012} 0 0.02" '
                     f'size="{r + 0.012}" rgba="{jr}" {vis}/>')
            xml = xml.replace(m_l.group(0), new)
    if getattr(p, "hide_base_cylinder", False):
        rep['name="base_cyl" type="cylinder" size="0.06 0.025" pos="0 0 1.0" mass="10.0" rgba="0.9 0.1 0.1 1"'] = \
            'name="base_cyl" type="cylinder" size="0.06 0.025" pos="0 0 1.0" mass="10.0" rgba="0.9 0.1 0.1 0"'
    if getattr(p, "viewer_shadows", False):
        rep['<quality shadowsize="0"/>'] = '<quality shadowsize="8192"/>'
        rep['<headlight diffuse="0.7 0.7 0.7" ambient="0.4 0.4 0.4"/>'] = \
            '<headlight diffuse="0.45 0.45 0.45" ambient="0.3 0.3 0.3"/>'
        rep['<light pos="2 2 4" dir="-0.4 -0.4 -1" diffuse="0.7 0.7 0.7" castshadow="false"/>'] = \
            ('<light pos="2 2 4" dir="-0.4 -0.4 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>'
             '<light name="sun" directional="true" pos="1 -1 6" dir="-0.25 0.35 -1" diffuse="0.75 0.75 0.75" '
             'specular="0.2 0.2 0.2" castshadow="true"/>')
    for old, new in rep.items():
        if old not in xml:
            print(f"[video] could not apply visual change (model text differs): {old[:50]}...", flush=True)
        xml = xml.replace(old, new)
    return xml


# ---- 6. viewer panel: replace the "close this window ..." line with the chosen mass and speed ----
import mujoco.viewer as _mjviewer  # noqa: E402

_launch_passive_orig = _mjviewer.launch_passive
_CURRENT = {"p": None}
_STOP_LINE = "close this window (or Ctrl+C) to stop - results are saved"


def _panel_line(p):
    if p is None:
        return ""
    speed = (f"approach speed {p.approach_velocity * 1e3:.0f} mm/s ({p.approach_velocity:g} m/s)"
             if p.drive_mode == "sim" else "speed set by your push on the sensor")
    return f"target mass {p.target_mass:g} kg   |   {speed}"


def _fix_text(t):
    return t.replace(_STOP_LINE, _panel_line(_CURRENT["p"])) if isinstance(t, str) else t


class _ViewerProxy:
    """Forwards everything to the real passive viewer; only rewrites the overlay text."""
    def __init__(self, handle):
        object.__setattr__(self, "_h", handle)

    def __getattr__(self, name):
        return getattr(self._h, name)

    def __setattr__(self, name, value):
        setattr(self._h, name, value)

    def set_texts(self, texts):
        if isinstance(texts, tuple) and texts and not isinstance(texts[0], tuple):
            texts = tuple(_fix_text(t) for t in texts)
        elif isinstance(texts, (list, tuple)):
            texts = [tuple(_fix_text(t) for t in x) for x in texts]
        return self._h.set_texts(texts)


def _launch_passive(*args, **kwargs):
    return _ViewerProxy(_launch_passive_orig(*args, **kwargs))


_mjviewer.launch_passive = _launch_passive
_init_orig = SafeDockingSim.__init__


def _init_remember_params(self, p, sensor_input=None):
    _CURRENT["p"] = p
    _init_orig(self, p, sensor_input=sensor_input)


SafeDockingSim.__init__ = _init_remember_params

# Use the safe versions everywhere inside impedance_control (run(), ros_main(), main()).
ic.Params = SafeParams
ic.DockingSim = SafeDockingSim
ic.build_mjcf = build_mjcf_video

if __name__ == "__main__":
    ic.main()
