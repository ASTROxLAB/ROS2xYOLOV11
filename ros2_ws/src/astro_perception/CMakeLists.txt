cmake_minimum_required(VERSION 3.16)
project(astro_perception LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-O3 -march=native -Wall -Wextra -Wno-unused-parameter)
endif()

# Find ROS 2 Packages
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Generate Custom Interfaces
rosidl_generate_interfaces(${PROJECT_NAME}
    "msg/StemRootPoint.msg"
    "msg/PlantDetection.msg"
    "msg/PlantDetectionArray.msg"
    "msg/ActuationEvent.msg"
    DEPENDENCIES builtin_interfaces sensor_msgs std_msgs
)

# TensorRT & CUDA paths: Auto-detect NVIDIA Jetson vs Desktop
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    message(STATUS "[astro_perception] Target is NVIDIA Jetson (aarch64) - Using native JetPack CUDA & TensorRT")
else()
    # Desktop fallback: check if conda/venv paths exist
    if(EXISTS "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/tensorrt_libs")
        set(TENSORRT_INCLUDE_DIR "/home/astrox/.local/src/TensorRT/include" CACHE PATH "" FORCE)
        set(TENSORRT_LIBRARY "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/tensorrt_libs/libnvinfer.so.11" CACHE FILEPATH "" FORCE)
        set(TENSORRT_PLUGIN_LIBRARY "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/tensorrt_libs/libnvinfer_plugin.so.11" CACHE FILEPATH "" FORCE)
        set(CUDA_RUNTIME_INCLUDE_DIR "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/nvidia/cuda_runtime/include" CACHE PATH "" FORCE)
        set(CUDA_CRT_INCLUDE_DIR "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/triton/backends/nvidia/include" CACHE PATH "" FORCE)
        set(CUDART_LIBRARY "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12" CACHE FILEPATH "" FORCE)
        set(NVRTC_INCLUDE_DIR "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/include" CACHE PATH "" FORCE)
        set(NVRTC_LIBRARY "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12" CACHE FILEPATH "" FORCE)
        set(CUDA_DRIVER_INCLUDE_DIR "/home/astrox/miniconda3/envs/venv/lib/python3.10/site-packages/nvidia/cuda_runtime/include" CACHE PATH "" FORCE)
        set(CUDA_DRIVER_LIBRARY "/usr/lib/x86_64-linux-gnu/libcuda.so" CACHE FILEPATH "" FORCE)
    endif()
endif()

# Shared perception core: ONE source of truth, the canonical NVIDIAxLAB/ASTROxCORE next to this repository
# (YOLOxLAB/{NVIDIAxLAB, ASTROxPERCEPTION_ROS2}). ros2_ws/src/astro_core is only a vendored copy for standalone
# bundles, refreshed with scripts/sync_core.sh. Override with -DASTRO_CORE_DIR=<path>.
set(_ASTRO_CANONICAL_CORE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../NVIDIAxLAB/ASTROxCORE")
if(NOT ASTRO_CORE_DIR)
    if(EXISTS "${_ASTRO_CANONICAL_CORE}/CMakeLists.txt")
        get_filename_component(ASTRO_CORE_DIR "${_ASTRO_CANONICAL_CORE}" ABSOLUTE)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../astro_core/CMakeLists.txt")
        set(ASTRO_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../astro_core")
        message(WARNING "[astro_perception] Canonical NVIDIAxLAB/ASTROxCORE not found: using the vendored copy "
                        "ros2_ws/src/astro_core (run scripts/sync_core.sh where both repositories exist).")
    else()
        message(FATAL_ERROR "[astro_perception] No ASTROxCORE found; pass -DASTRO_CORE_DIR=<path to ASTROxCORE>")
    endif()
endif()
message(STATUS "[astro_perception] Perception core: ${ASTRO_CORE_DIR}")
add_subdirectory(${ASTRO_CORE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/core)

# C++ Component Node Library
add_library(astro_perception_component SHARED
    src/astro_perception_component.cpp
)
target_include_directories(astro_perception_component PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(astro_perception_component PUBLIC
    ${cpp_typesupport_target}
    rclcpp::rclcpp
    rclcpp_components::component
    sensor_msgs::sensor_msgs
    std_msgs::std_msgs
    astro_core
)
set_target_properties(astro_perception_component PROPERTIES
    BUILD_RPATH "${ASTRO_CORE_RPATH}"
    INSTALL_RPATH "${ASTRO_CORE_RPATH}"
)

# Register Component with rclcpp_components
rclcpp_components_register_nodes(astro_perception_component "astro::AstroPerceptionComponent")

# Standalone Executable Node Target
add_executable(astro_perception_node
    src/astro_perception_node.cpp
)
target_link_libraries(astro_perception_node PRIVATE
    astro_perception_component
    ${cpp_typesupport_target}
    rclcpp::rclcpp
    rclcpp_components::component
    sensor_msgs::sensor_msgs
    std_msgs::std_msgs
    astro_core
)
set_target_properties(astro_perception_node PROPERTIES
    BUILD_RPATH "${ASTRO_CORE_RPATH}"
    INSTALL_RPATH "${ASTRO_CORE_RPATH}"
)

# Install
install(TARGETS
    astro_perception_component
    astro_perception_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
    DESTINATION include
)

install(DIRECTORY launch config
    DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_libraries(astro_perception_component)
ament_export_dependencies(rclcpp rclcpp_components sensor_msgs std_msgs builtin_interfaces rosidl_default_runtime)

ament_package()
