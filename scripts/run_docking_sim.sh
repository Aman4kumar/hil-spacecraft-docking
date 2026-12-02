#!/usr/bin/env bash
# Docking simulation only (no sensor, no robot) with the impedance controller.
# The target drifts toward the chaser after a short delay, is captured by the probe/drogue latch,
# the end-effector yields under impedance control and returns to its set-point.
#
#   ./scripts/run_docking_sim.sh                         # 1,030 kg target at 0.08 m/s
#   MASS=500 SPEED=0.05 ./scripts/run_docking_sim.sh      # other target mass [kg] / approach speed [m/s]
#   DELAY=15 DURATION=60 ./scripts/run_docking_sim.sh     # start delay / run length [s] (0 = until window closed)
#
# Requires the workspace to be built and sourced (see README). Results: $HIL_DOCKING_LOG_DIR or ~/hil_docking_logs.
set -euo pipefail
dec() { [[ $1 == *.* ]] && echo "$1" || echo "$1.0"; }     # ROS double parameters need a decimal point
MASS=$(dec "${MASS:-1030}")
SPEED=$(dec "${SPEED:-0.08}")
DELAY=$(dec "${DELAY:-5}")
DURATION=$(dec "${DURATION:-0}")
echo "target ${MASS} kg at ${SPEED} m/s, starts after ${DELAY} s, duration ${DURATION} s (0 = until the window is closed)"

SHARE=$(ros2 pkg prefix hil_docking)/share/hil_docking
exec ros2 run hil_docking impedance_control_rt.py --ros-args \
    --params-file "$SHARE/config/impedance_control_safe.yaml" \
    -p drive_mode:=sim -p controller_mode:=impedance -p base_mode:=capture \
    -p target_mass:="$MASS" -p approach_velocity:="$SPEED" \
    -p start_delay_s:="$DELAY" -p duration:="$DURATION"
