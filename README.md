# Hardware-in-the-Loop Spacecraft Docking — Impedance Control

![Status](https://img.shields.io/badge/status-active%20development-brightgreen)
![Thesis](https://img.shields.io/badge/M.Tech.%20thesis-ongoing-blue)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-orange)

**M.Tech. thesis project (ISRO-sponsored), Robotics, IIT Jodhpur**
*Spacecraft Docking Soft Impact Dynamics Modelling and Simulation Using Two Ground-Based Robotic Manipulators*

A ROS 2 + MuJoCo framework that simulates the soft-impact phase of spacecraft docking. A free-floating
chaser spacecraft uses a 3-DOF arm with a docking probe to capture a free-floating target with a conical
drogue. An **end-effector impedance controller** built on the exact free-floating dynamics absorbs the
impact. The target can follow a scripted approach, or be pushed by a **real 6-axis ATI Axia80
force/torque sensor** (hardware-in-the-loop).

<p align="center">
  <img src="docs/images/ur5_ati_setup.jpg" width="49%" alt="UR5 robot and the ATI Axia80 6-axis F/T sensor">
  <img src="docs/images/simulation_scene.png" width="40%" alt="MuJoCo docking scene: chaser base, 3-link arm with probe, target with drogue">
</p>
<p align="center"><i>Left: the real set-up, where a push on the ATI Axia80 6-axis F/T sensor drives the simulated docking (right) live.</i></p>

---

## Project status

This is an **ongoing** M.Tech. thesis project, and the repository is updated as the work progresses.

- [x] Free-floating docking simulation with the end-effector impedance controller
- [x] ATI Axia80 F/T sensor calibration on the UR5 wrist
- [x] Hardware-in-the-loop with the real sensor, and the sensor-latency fix (21 ms → 1.4 ms)
- [ ] 🔄 **Real-to-sim for the F/T sensor** (in progress): calibrate the contact model against UR5–sensor experiments and use it as a virtual F/T sensor

## Highlights

- **Free-floating dynamics.** The controller uses the reduced (generalized-Jacobian) dynamics of a
  free-floating base: `H* = Hm − Hbmᵀ Hb⁻¹ Hbm` and `J* = Jm − Jb Hb⁻¹ Hbm`. It does not use
  fixed-base kinematics.
- **Impedance control with wrist F/T feedback.** The target behaviour is
  `ẍ_d = M_d⁻¹ [F + K(x_d − x) − D ẋ]`, where `M_d` is the end-effector's natural inertia.
  The gains `K` and `D` are designed from the docking specs (reduced mass, approach speed, allowed
  stroke, ζ = 1), so the target does not rebound.
- **Physical contact model.** Hunt–Crossley contact is computed analytically on the exact
  probe/drogue geometry (`F = k δⁿ [1 + 8(1−e)/(5e) · δ̇/v_in]`), with Coulomb friction applied
  equally and oppositely to both bodies. It does not depend on MuJoCo's mass-dependent soft contact.
- **Realistic capture latch.** The latch closes only when the probe seats on the socket bottom,
  centred within 4 mm and below the mechanism's speed limit. Faster arrivals are refused.
- **Thruster logic for capture.** The base is held on approach, drifts freely during contact, and is
  held again after the latch closes. This logic includes anti-windup and a latch re-arm.
- **Hardware-in-the-loop.** A tared ATI Axia80 wrench at 500 Hz drives the target
  (`speed = impulse / mass`). The node checks for stale sensor data and clips the push force.
- **Real-time visualisation.** The MuJoCo viewer runs in a separate process through shared memory,
  so the physics keeps a real-time factor of about 1.0.

## Hardware set-up and sensor calibration

Before any HIL run, the ATI Axia80-M20 was checked against known weights. The sensor was mounted on the **UR5 wrist**,
and a light box on top held the weights (0.5 kg and 0.944 kg). The UR5 turned only its wrist, so that each axis in
turn pointed along gravity. Each test followed the same steps: 30 min warm-up, zero with the box in place, add the
weight, read the change, then remove it to check for drift.

| | |
|---|---|
| <img src="docs/images/ati_on_ur5_wrist.jpg" width="100%" alt="ATI Axia80 mounted on the UR5 wrist"> | <img src="docs/images/calibration_weight_box.jpg" width="75%" alt="Weight box on the ATI sensor"> |
| ATI Axia80-M20 on the **UR5 wrist** | Box on the sensor that holds the calibration weights |

| Axis | Weight | Expected [N] | Measured [N] | Error |
|---|---|---|---|---|
| F<sub>x</sub> | 0.5 kg | 4.903 | 4.863 | −0.83 % |
| F<sub>x</sub> | 0.944 kg | 9.257 | 9.193 | −0.69 % |
| F<sub>y</sub> | 0.5 kg | 4.903 | 4.827 | −1.56 % |
| F<sub>y</sub> | 0.944 kg | 9.257 | 9.158 | −1.07 % |
| F<sub>z</sub> | 0.5 kg | 4.903 | 4.868 | −0.73 % |
| F<sub>z</sub> | 0.944 kg | 9.257 | 9.084 | −1.87 % |

**All six checks are within ±2 %**, so the factory calibration is kept. Without load the sensor also reads a bias of
about −4.3 N in F<sub>z</sub>. `ft_relay_node` removes it with an automatic tare at start-up (re-tare via the
`TareSensor` service), and it zeroes the force if the sensor stream stops for more than 100 ms.

<p align="center"><img src="docs/images/sensor_calibration_x.png" width="720" alt="Sensitivity check of the X axis"></p>

## Architecture

```mermaid
flowchart LR
    ATI["ATI Axia80<br/>6-axis F/T sensor"] -->|EtherNet/RDT 500 Hz| DRV["net_ft_driver"]
    DRV -->|WrenchStamped| RELAY["ft_relay_node<br/>tare + stale check"]
    RELAY -->|/hil/ft_tared| NODE

    subgraph NODE["impedance_control (MuJoCo, 2 kHz physics / 500 Hz control)"]
        direction TB
        TGT["Free-floating target<br/>+ conical drogue"] <-->|"Hunt–Crossley contact<br/>+ capture latch"| ARM["Chaser base + 3R arm<br/>+ wrist F/T + probe"]
        CTRL["Impedance controller<br/>(free-floating reduced dynamics)"] --> ARM
        ARM -->|virtual wrist F/T| CTRL
        THR["Base thrusters<br/>capture / hold / free"] --> ARM
    end

    NODE --> VIEW["Viewer process<br/>(shared memory)"]
    NODE -->|/impedance_control/*| TOPICS["status · ee_wrench<br/>joint_states · contact_force"]
    NODE --> LOGS["log.csv · summary.json<br/>docking.png"]
```

## Results

### Simulation

The reference scenario is a **1,030 kg target approaching at 0.08 m/s** with impedance control,
the base in capture mode, and the 1,030 kg chaser. It runs headless from this repository:

| Metric | Value |
|---|---|
| Captured | ✅ at 4.95 s, seating speed 79 mm/s (latch limit 150 mm/s) |
| Peak contact force | 157 N (design prediction for the seating impact: 138 N) |
| Max end-effector deflection | 36 mm, returns to the set-point with no rebound |
| Peak joint torques | 78 / 77 / 5 Nm (limits 250 / 150 / 100 Nm), no saturation |
| Chaser base displacement / rotation | ≤ 25 mm / ≤ 0.03° |
| Latch refusals | 0 |

<p align="center">
  <img src="docs/images/docking_result_1030kg.png" width="900" alt="Docking time histories: contact force, probe depth, EE deflection, joint torques, base displacement, speeds">
</p>

<p align="center">
  <img src="docs/images/wrist_ft_at_capture.png" width="560" alt="Wrist F/T, probe depth, speed and deflection around seating">
</p>

### Hardware-in-the-loop with the real sensor

A run with the real ATI Axia80 sensor. A push on the sensor accelerates a 200 kg target, and the impedance
controller captures it at the 30 s mark. The end-effector gives way by about 22 mm and returns, with peak joint
torque under 15 Nm.

<p align="center"><img src="docs/images/real_sensor_hil_200kg.png" width="900" alt="Real-sensor HIL run, 200 kg target"></p>

### Sensor latency

The docking node originally handled only about 1 in 10 sensor messages, and each force was about 21 ms old by the time it was used.
Draining the ROS 2 queue every control step cut the **force age from 21 ms to 1.4 ms**, and the node now uses **99 % of
the 500 Hz stream**.

<p align="center"><img src="docs/images/latency_before_after.png" width="900" alt="Sensor latency before and after"></p>

## System model

| | |
|---|---|
| **Chaser** | 1,000 kg free-floating base (0.8 m cube) and a 3R planar arm with a wrist F/T sensor and a probe (tip Ø30 mm). Total 1,030 kg. Joint torque limits 250 / 150 / 100 Nm. Thrusters 50 N / 40 Nm per axis. |
| **Target** | Free-floating, mass configurable (`target_mass`). Conical drogue: Ø120 mm mouth, 30° funnel 65 mm deep, socket Ø44 × 30 mm. |
| **Contact** | Hunt–Crossley, k = 2·10⁵ N/m, restitution 0.5, friction 0.1. |
| **Simulation** | Zero gravity. Physics at 2 kHz. Control and virtual F/T at 500 Hz, with measured Axia80 noise. |
| **Task space** | Probe tip x, z and pitch, relative to the chaser base. |

## Repository layout

```
hil-spacecraft-docking/
├── hil_docking/
│   ├── impedance_control.py        # physics, contact, latch, virtual F/T, controller, ROS 2 node, CLI, sweep
│   ├── impedance_control_safe.py   # realistic chaser, thruster anti-windup, latch re-arm, HIL force limits
│   ├── impedance_control_rt.py     # same node, viewer in a separate process (real-time)
│   ├── ft_relay_node.py            # ATI wrench → tare + stale detection → /hil/ft_tared
│   ├── ft_csv_recorder.py          # record raw F/T to CSV + plots
│   └── plot_hil_ft_run.py          # plot a docking run around seating
├── launch/                         # interactive launch files (asks mode, mass, speed, thrusters)
├── config/                         # all parameters (YAML)
├── models/                         # reference MJCF of the generated docking scene
├── srv/TareSensor.srv              # software tare service
├── scripts/                        # one-command runners: simulation, hardware-in-the-loop
└── docs/images/                    # figures used in this README
```

## Requirements

- Ubuntu 22.04, **ROS 2 Humble**
- Python 3.10, `mujoco` (tested with 3.12), `numpy`, `scipy`, `matplotlib`
- For HIL only: ATI Axia80 sensor and [`ros2_net_ft_driver`](https://github.com/gbartyzel/ros2_net_ft_driver)

## Build

```bash
mkdir -p ~/docking_ws/src && cd ~/docking_ws/src
git clone https://github.com/Aman4kumar/hil-spacecraft-docking.git hil_docking
cd ~/docking_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select hil_docking
source install/setup.bash
```

## Run

**Simulation only** (the target drifts in by itself):

```bash
./src/hil_docking/scripts/run_docking_sim.sh                    # 1,030 kg target at 0.08 m/s
MASS=500 SPEED=0.05 ./src/hil_docking/scripts/run_docking_sim.sh
```

**Hardware-in-the-loop** (push the real sensor to drive the target):

```bash
# terminal 1: sensor driver
ros2 launch net_ft_driver net_ft_broadcaster.launch.py ip_address:=192.168.1.1 \
    sensor_type:=ati_axia rdt_sampling_rate:=500 use_hardware_biasing:=true
# terminal 2: tare relay + docking node
MASS=500 ./src/hil_docking/scripts/run_hil_sensor.sh
```

**Launch file** (asks for the options at start, or pass them as arguments):

```bash
ros2 launch hil_docking impedance_control_safe.launch.py
ros2 launch hil_docking impedance_control_safe.launch.py drive_mode:=sim target_mass:=200.0 approach_velocity:=0.05
ros2 launch hil_docking impedance_control_safe.launch.py lateral_offset:=0.02 misalignment_deg:=5.0
```

**Without ROS** (same physics and controller, plain Python):

```bash
cd src/hil_docking/hil_docking
python3 impedance_control.py --no-ros --headless                 # one scenario, files only
python3 impedance_control.py --no-ros --headless --sweep         # robustness sweep (speed × offset × misalignment × stiffness × model error)
```

### Key parameters

| Parameter | Meaning |
|---|---|
| `drive_mode` | `sim` (scripted approach) or `sensor` (the real F/T sensor pushes the target) |
| `target_mass`, `approach_velocity` | target mass [kg] and approach speed [m/s] |
| `base_mode` | `capture` (realistic thruster schedule), `hold` (thrusters always on), `free` |
| `lateral_offset`, `misalignment_deg` | approach errors |
| `gains` | `auto` (designed from the specs) or explicit K/D |
| `duration` | simulated seconds, `0` = until the window is closed |

### ROS 2 interface

| Topic | Type | Content |
|---|---|---|
| `/hil/ft_tared` (sub) | `geometry_msgs/WrenchStamped` | tared sensor wrench (HIL input) |
| `/impedance_control/ee_wrench` | `geometry_msgs/WrenchStamped` | virtual wrist F/T at 500 Hz |
| `/impedance_control/contact_force` | `std_msgs/Float64` | probe–drogue contact force |
| `/impedance_control/joint_states` | `sensor_msgs/JointState` | arm joint states |
| `/impedance_control/status` | `std_msgs/String` (JSON) | phase, speeds, latch state, thrusters |

Each run writes `log.csv`, `summary.json` (design and results), `docking.png` and the generated
`model.xml` to `~/hil_docking_logs/<timestamp>/`. Set `HIL_DOCKING_LOG_DIR` or the `output_dir`
parameter to change the location.

## Tech stack

ROS 2 Humble · MuJoCo · Python (NumPy, SciPy, Matplotlib) · UR5 robot · ATI Axia80 F/T sensor · SolidWorks (mechanism design)

## Author

**Aman Kumar Anand**, M.Tech. Robotics, IIT Jodhpur ·
[LinkedIn](https://www.linkedin.com/in/aman-kumar-anand-a00649198/) · [GitHub](https://github.com/Aman4kumar)

---

© 2026 Aman Kumar Anand. All rights reserved. Private research code. Not for redistribution without permission.
