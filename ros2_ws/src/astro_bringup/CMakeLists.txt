cmake_minimum_required(VERSION 3.16)
project(astro_bringup NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch config systemd DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/add_service.sh scripts/add_hotspot.sh DESTINATION lib/${PROJECT_NAME})

ament_package()
