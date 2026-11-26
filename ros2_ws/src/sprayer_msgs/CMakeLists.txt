cmake_minimum_required(VERSION 3.16)
project(sprayer_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  # Spraying App <-> sprayer_control (interface v0.1 by Ksattra, v0.2 additions marked in the files)
  "msg/SolenoidChannel.msg"
  "msg/SolenoidMap.msg"
  "msg/NozzleZone.msg"
  "msg/NozzleZoneArray.msg"
  "msg/SprayRecord.msg"
  # trigger line per camera (v0.3)
  "msg/TriggerLine.msg"
  "msg/TriggerLineArray.msg"
  # vision -> sprayer_control
  "msg/SprayTarget.msg"
  "msg/SprayTargetArray.msg"
  # sprayer_control <-> hardware bridge
  "msg/ValveCommand.msg"
  "msg/BoomCommand.msg"
  "msg/HardwareStatus.msg"
  DEPENDENCIES builtin_interfaces std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
