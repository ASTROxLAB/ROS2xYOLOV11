cmake_minimum_required(VERSION 3.16)
project(astro_sprayer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(std_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(sprayer_msgs REQUIRED)

add_library(valve_timer STATIC src/valve_timer.cpp)
target_include_directories(valve_timer PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_library(astro_sprayer_components SHARED
  src/spray_logic.cpp
  src/valve_board.cpp
  src/sim_targets.cpp)
target_link_libraries(astro_sprayer_components PUBLIC valve_timer)
if(DEFINED sprayer_msgs_TARGETS)
  # ROS 2 Iron, Jazzy, Kilted, Lyrical, Rolling
  target_link_libraries(astro_sprayer_components PUBLIC
    rclcpp::rclcpp
    rclcpp_components::component
    ${std_msgs_TARGETS}
    ${diagnostic_msgs_TARGETS}
    ${sprayer_msgs_TARGETS})
else()
  # ROS 2 Foxy, Galactic, Humble (JetPack 6)
  ament_target_dependencies(astro_sprayer_components PUBLIC
    rclcpp rclcpp_components std_msgs diagnostic_msgs sprayer_msgs)
endif()

rclcpp_components_register_node(astro_sprayer_components
  PLUGIN "astro_sprayer::SprayerControl" EXECUTABLE spray_logic)
rclcpp_components_register_node(astro_sprayer_components
  PLUGIN "astro_sprayer::FakeValveBoard" EXECUTABLE valve_board)
rclcpp_components_register_node(astro_sprayer_components
  PLUGIN "astro_sprayer::BenchTargets" EXECUTABLE sim_targets)

install(TARGETS valve_timer astro_sprayer_components
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_valves test/test_valves.cpp)
  target_link_libraries(test_valves valve_timer)

  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_system.py TIMEOUT 120)
endif()

ament_package()
