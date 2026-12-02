#!/usr/bin/env python3
"""impedance_control_safe: same questions as impedance_control.launch.py, but runs impedance_control_safe.py
(fast-push/floating fix, post-docking swing fix, 5 s start delay in sim mode, shadows, silver-grey base,
mass + speed shown in the viewer panel).

Asks at start (press Enter = default):
  1. simulation (target drifts in by itself)  or  real F/T sensor (you push the target)
  2. target mass [kg]
  3. approach speed [m/s]  -- simulation only (with the sensor the speed comes from your push)
  4. thrusters: c = realistic capture (off during contact, on after latch) | h = always on | f = off

Skip the questions by giving the values:
  ros2 launch hil_docking impedance_control_safe.launch.py drive_mode:=sim target_mass:=200.0 approach_velocity:=0.05
  ros2 launch hil_docking impedance_control_safe.launch.py drive_mode:=sensor target_mass:=20.0
Other options: controller_mode:=impedance|compliance|none  base_mode:=capture|hold|free  lateral_offset:=0.02
               misalignment_deg:=5.0  duration:=0.0 (0 = until you close the window)  enable_viewer:=false
New here:     start_delay_s:=5.0 (sim mode wait before the target moves)  hil_force_max:=15.0 (sensor push limit, 0 = off)
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ASK = "ask"
DEFAULT_MASS = 200.0
DEFAULT_SPEED = 0.05
CHASER_MASS = 1030.0        # kg: 1,000 kg base (0.8 m cube) + arm, defaults of impedance_control_safe.py
LATCH_LIMIT = 0.15          # m/s, must match capture_max_speed in config/impedance_control.yaml

ARGS = [  # name, default, type, description
    ("drive_mode", ASK, str, "sim | sensor (real F/T pushes the target); 'ask' = ask at start"),
    ("target_mass", ASK, float, "target mass [kg]; 'ask' = ask at start"),
    ("approach_velocity", ASK, float, "approach speed [m/s] (sim only); 'ask' = ask at start"),
    ("controller_mode", "impedance", str, "impedance | compliance | none"),
    ("base_mode", ASK, str, "capture (realistic) | hold (always on) | free (no thrusters); 'ask' = ask"),
    ("enable_viewer", "true", bool, "MuJoCo viewer"),
    ("lateral_offset", "0.0", float, "lateral offset [m]"),
    ("misalignment_deg", "0.0", float, "drogue misalignment [deg]"),
    ("duration", "0.0", float, "simulated time [s]; 0 = run until you close the window"),
    ("initial_gap", "0.30", float, "start distance probe tip -> drogue mouth [m]"),
    ("start_delay_s", "5.0", float, "sim mode: seconds the target waits at rest before it starts moving"),
    ("hil_force_max", "0.0", float, "sensor mode: clip the hand push to this force [N]; 0 = no limit"),
]


def _interactive():
    return sys.stdin.isatty() or os.environ.get("IMPEDANCE_CONTROL_FORCE_PROMPT") == "1"


def _ask_float(prompt, default, lo, hi):
    while True:
        r = input(f"{prompt} [{default}]: ").strip()
        if r == "":
            return default
        try:
            v = float(r)
        except ValueError:
            print("  please type a number"); continue
        if lo <= v <= hi:
            return v
        print(f"  must be between {lo} and {hi}")


def _setup(context):
    val = {n: LaunchConfiguration(n).perform(context) for n, *_ in ARGS}
    ask = _interactive()

    # 1) simulation or real sensor
    drive = val["drive_mode"]
    if drive == ASK:
        if ask:
            print("\n=== Docking with impedance control ===")
            print("  1 = simulation   (target drifts toward the arm by itself; you choose mass AND speed)")
            print("  2 = real F/T sensor (you push the real ATI sensor to move the target; you choose only mass)")
            r = input("Select [1]: ").strip()
            drive = "sensor" if r == "2" else "sim"
        else:
            drive = "sim"
    if drive not in ("sim", "sensor"):
        raise RuntimeError(f"drive_mode must be sim or sensor, got {drive!r}")

    # 2) target mass
    mass = val["target_mass"]
    if mass == ASK:
        default_mass = DEFAULT_MASS   # 200 kg also for the sensor: a light hand tap (~5 N*s) gives ~25 mm/s
        mass = _ask_float("Target mass in kg (chaser is 1030 kg)", default_mass, 1.0, 100000.0) if ask else default_mass
    mass = float(mass)

    # 3) speed: simulation only; with the sensor the speed comes from the push
    speed = val["approach_velocity"]
    if drive == "sensor":
        speed = 0.0
        push = 0.05 * mass  # impulse (N s) for ~0.05 m/s
        print(f"\nReal-sensor mode: target {mass:g} kg starts at rest. Your push sets the speed "
              f"(speed = force x time / mass). Example: 5 N for {push / 5:.2g} s gives ~0.05 m/s. "
              f"Docking needs <= {LATCH_LIMIT} m/s at seating; faster = LATCH REFUSED. "
              f"A light hand tap is ~5 N*s -> {5.0 / mass * 1e3:.0f} mm/s on this mass.")
        print("Needs the sensor driver and ft_relay_node running (publishing /hil/ft_tared).\n")
    else:
        if speed == ASK:
            speed = _ask_float(f"Approach speed in m/s (realistic 0.02-0.10; latch refuses above {LATCH_LIMIT})",
                               DEFAULT_SPEED, 0.001, 1.0) if ask else DEFAULT_SPEED
        speed = float(speed)
        f_est = 1900.0 * speed
        note = "  -> above the latch limit: expect NO capture" if speed > LATCH_LIMIT else ""
        print(f"\nSimulation: target {mass:g} kg at {speed:g} m/s. Expected seating impact ~{f_est:.0f} N; "
              f"stack drift after capture ~{mass * speed / (mass + CHASER_MASS) * 1e3:.0f} mm/s (base_mode:=hold to stop it).{note}\n")

    # 4) thrusters
    base = val["base_mode"]
    if base == ASK:
        if ask:
            print("Chaser thrusters:")
            print("  c = realistic capture: hold on approach -> OFF (free drift) 5 cm before contact -> ON 1 s after latch")
            print("  h = always on (hold the base the whole time)")
            print("  f = off (free-floating: the base drifts back after capture = momentum)")
            r = input("Select [c]: ").strip().lower()
            base = {"h": "hold", "hold": "hold", "f": "free", "free": "free"}.get(r, "capture")
        else:
            base = "capture"
    if base not in ("free", "hold", "capture"):
        raise RuntimeError(f"base_mode must be free, hold or capture, got {base!r}")
    print("Base: " + {"hold": "thrusters always ON (<= 20 N)",
                      "capture": "thrusters ON -> free drift at contact -> ON after latch (realistic)",
                      "free": "free-floating (no thrusters): the base WILL drift back after capture (momentum)"}[base] + "\n")

    params = {"drive_mode": drive, "target_mass": mass, "approach_velocity": speed, "base_mode": base}
    for n, _, t, _ in ARGS:
        if n in params:
            continue
        v = val[n]
        params[n] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    cfg = os.path.join(get_package_share_directory("hil_docking"), "config", "impedance_control_safe.yaml")
    return [Node(package="hil_docking", executable="impedance_control_safe.py", name="impedance_control",
                 output="screen", emulate_tty=True, parameters=[cfg, params])]


def generate_launch_description():
    decl = [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, _, h in ARGS]
    return LaunchDescription(decl + [OpaqueFunction(function=_setup)])
