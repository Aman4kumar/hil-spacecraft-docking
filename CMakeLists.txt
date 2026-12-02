cmake_minimum_required(VERSION 3.8)
project(hil_docking)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# ---------- interfaces ----------
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/TareSensor.srv"
)

# ---------- Python nodes / tools ----------
install(PROGRAMS
  hil_docking/impedance_control.py
  hil_docking/impedance_control_safe.py
  hil_docking/impedance_control_rt.py
  hil_docking/ft_relay_node.py
  hil_docking/ft_csv_recorder.py
  hil_docking/plot_hil_ft_run.py
  DESTINATION lib/${PROJECT_NAME}
)

# ---------- launch, config, models ----------
install(DIRECTORY launch config models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
