#!/usr/bin/env bash
# Hardware-in-the-loop docking: a real ATI Axia80 F/T sensor pushes the simulated target.
# Pressing the sensor (compression, -Fz) accelerates the target toward the chaser
# (speed = impulse / mass); the impedance controller then handles contact and capture.
#
# Start the sensor driver first, in another terminal (ros2_net_ft_driver):
#   ros2 launch net_ft_driver net_ft_broadcaster.launch.py ip_address:=192.168.1.1 \
#        sensor_type:=ati_axia rdt_sampling_rate:=500 use_hardware_biasing:=true
# then:
#   ./scripts/run_hil_sensor.sh               # 500 kg target
#   MASS=200 ./scripts/run_hil_sensor.sh
#
# Keep the sensor unloaded for the first ~2 s: ft_relay_node captures the zero (tare) at start-up.
set -euo pipefail
dec() { [[ $1 == *.* ]] && echo "$1" || echo "$1.0"; }
MASS=$(dec "${MASS:-500}")
SHARE=$(ros2 pkg prefix hil_docking)/share/hil_docking

ros2 run hil_docking ft_relay_node.py &        # raw wrench -> tared /hil/ft_tared
RELAY=$!
trap 'kill -INT $RELAY 2>/dev/null; wait $RELAY 2>/dev/null' EXIT
sleep 2

ros2 run hil_docking impedance_control_rt.py --ros-args \
    --params-file "$SHARE/config/impedance_control_safe.yaml" \
    -p drive_mode:=sensor -p controller_mode:=impedance -p base_mode:=capture \
    -p target_mass:="$MASS" -p approach_velocity:=0.0 -p sensor_topic:=/hil/ft_tared
