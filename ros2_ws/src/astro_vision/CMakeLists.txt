cmake_minimum_required(VERSION 3.16)
project(astro_vision LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter)
endif()
if(CMAKE_COMPILER_IS_GNUCXX)
    add_compile_options(-Wno-psabi)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sprayer_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/StemRootPoint.msg"
    "msg/PlantDetection.msg"
    "msg/PlantDetectionArray.msg"
    "msg/ActuationEvent.msg"
    DEPENDENCIES builtin_interfaces sensor_msgs std_msgs
)

set(_COMMONS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../astro_commons")
if(NOT EXISTS "${_COMMONS_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "[astro_vision] astro_commons not found at ${_COMMONS_DIR}")
endif()
add_subdirectory(${_COMMONS_DIR} ${CMAKE_CURRENT_BINARY_DIR}/commons)
message(STATUS "[astro_vision] Backends: TensorRT=${ASTRO_HAS_TENSORRT}, CUDA_Prep=${ASTRO_HAS_CUDA_PREPROCESS}, OpenVINO=${ASTRO_HAS_OPENVINO}")

add_library(astro_vision_component SHARED
    src/vision_node.cpp
)
target_include_directories(astro_vision_component PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(astro_vision_component PUBLIC
    ${cpp_typesupport_target}
    astro_commons
)
if(DEFINED sprayer_msgs_TARGETS)
    # ROS 2 Iron, Jazzy, Kilted, Lyrical, Rolling
    target_link_libraries(astro_vision_component PUBLIC
        ${sprayer_msgs_TARGETS}
        rclcpp::rclcpp
        rclcpp_components::component
        sensor_msgs::sensor_msgs
        std_msgs::std_msgs
    )
else()
    # ROS 2 Foxy, Galactic, Humble (JetPack 6)
    ament_target_dependencies(astro_vision_component PUBLIC
        rclcpp rclcpp_components sensor_msgs std_msgs sprayer_msgs
    )
endif()
set_target_properties(astro_vision_component PROPERTIES
    BUILD_RPATH "${ASTRO_COMMONS_RPATH}"
    INSTALL_RPATH "${ASTRO_COMMONS_RPATH}"
)

rclcpp_components_register_nodes(astro_vision_component "astro::VisionNode")

add_executable(vision_node
    src/vision_main.cpp
)
target_link_libraries(vision_node PRIVATE
    astro_vision_component
)
set_target_properties(vision_node PROPERTIES
    BUILD_RPATH "${ASTRO_COMMONS_RPATH}"
    INSTALL_RPATH "${ASTRO_COMMONS_RPATH}"
)

install(TARGETS
    astro_vision_component
    vision_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_camera test/test_camera.cpp TIMEOUT 60)
    target_link_libraries(test_camera astro_vision_component)
    set_target_properties(test_camera PROPERTIES BUILD_RPATH "${ASTRO_COMMONS_RPATH}")

    # the whole node needs OpenVINO and the model in weights/ (not in git; pack_team_ws.sh copies it)
    if(ASTRO_HAS_OPENVINO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../weights/ASTROx_b2.fp16.bin")
        find_package(launch_testing_ament_cmake REQUIRED)
        add_launch_test(test/test_vision.py TIMEOUT 180)
    else()
        message(STATUS "[astro_vision] test_vision.py not run: needs OpenVINO and weights/ASTROx_b2.fp16.bin")
    endif()
endif()

ament_export_include_directories(include)
ament_export_libraries(astro_vision_component)
ament_export_dependencies(rclcpp rclcpp_components sensor_msgs std_msgs builtin_interfaces sprayer_msgs rosidl_default_runtime)

ament_package()
