# Shared C++ code: inference, preprocessing, YOLO decoding, tracking and the trigger line.

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio dnn)
message(STATUS "Found OpenCV ${OpenCV_VERSION}")

option(ENABLE_TENSORRT "Enable NVIDIA TensorRT backend when headers/libs are present" ON)
set(TENSORRT_ROOT "" CACHE PATH "TensorRT root directory")
set(CUDA_RUNTIME_ROOT "" CACHE PATH "CUDA runtime root directory")

set(_trt_inc_hints
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
    /usr/local/cuda/include
    /usr/include
)
set(_trt_lib_hints
    /usr/lib/x86_64-linux-gnu
    /usr/lib/aarch64-linux-gnu
    /usr/local/cuda/lib64
    /usr/lib
)
set(_cuda_inc_hints /usr/local/cuda/include /usr/include)
set(_cuda_lib_hints /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
set(_cuda_crt_hints /usr/local/cuda/include /usr/include)

foreach(_root_var TENSORRT_ROOT)
    if(${_root_var})
        list(APPEND _trt_inc_hints "${${_root_var}}/include")
        list(APPEND _trt_lib_hints "${${_root_var}}/lib" "${${_root_var}}/lib64")
    endif()
    if(DEFINED ENV{${_root_var}} AND NOT "$ENV{${_root_var}}" STREQUAL "")
        list(APPEND _trt_inc_hints "$ENV{${_root_var}}/include")
        list(APPEND _trt_lib_hints "$ENV{${_root_var}}/lib" "$ENV{${_root_var}}/lib64")
    endif()
endforeach()

if(CUDA_RUNTIME_ROOT)
    list(APPEND _cuda_inc_hints "${CUDA_RUNTIME_ROOT}/include")
    list(APPEND _cuda_lib_hints "${CUDA_RUNTIME_ROOT}/lib" "${CUDA_RUNTIME_ROOT}/lib64")
    list(APPEND _cuda_crt_hints "${CUDA_RUNTIME_ROOT}/include")
endif()
if(DEFINED ENV{CUDA_RUNTIME_ROOT} AND NOT "$ENV{CUDA_RUNTIME_ROOT}" STREQUAL "")
    list(APPEND _cuda_inc_hints "$ENV{CUDA_RUNTIME_ROOT}/include")
    list(APPEND _cuda_lib_hints "$ENV{CUDA_RUNTIME_ROOT}/lib" "$ENV{CUDA_RUNTIME_ROOT}/lib64")
    list(APPEND _cuda_crt_hints "$ENV{CUDA_RUNTIME_ROOT}/include")
endif()

# Also check local user/conda Python environments when building on desktop workstations
if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
    if(EXISTS "$ENV{HOME}/.local/src/TensorRT/include")
        list(APPEND _trt_inc_hints "$ENV{HOME}/.local/src/TensorRT/include")
    endif()
    file(GLOB _home_trt_libs "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/tensorrt_libs"
                             "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/tensorrt_libs"
                             "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/tensorrt_libs"
                             "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/tensorrt_libs")
    if(_home_trt_libs)
        list(APPEND _trt_lib_hints ${_home_trt_libs})
    endif()
    file(GLOB _home_cudart "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/nvidia/cuda_runtime"
                           "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/nvidia/cuda_runtime"
                           "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/nvidia/cuda_runtime"
                           "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/nvidia/cuda_runtime")
    foreach(_d ${_home_cudart})
        list(APPEND _cuda_inc_hints "${_d}/include")
        list(APPEND _cuda_lib_hints "${_d}/lib")
        list(APPEND _cuda_crt_hints "${_d}/include")
    endforeach()
    file(GLOB _home_nvrtc "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/nvidia/cuda_nvrtc"
                          "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/nvidia/cuda_nvrtc"
                          "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/nvidia/cuda_nvrtc"
                          "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/nvidia/cuda_nvrtc")
    foreach(_d ${_home_nvrtc})
        list(APPEND _cuda_inc_hints "${_d}/include")
        list(APPEND _cuda_lib_hints "${_d}/lib")
    endforeach()
    file(GLOB _home_triton_crt "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/triton/backends/nvidia/include"
                               "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/triton/backends/nvidia/include"
                               "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/triton/backends/nvidia/include"
                               "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/triton/backends/nvidia/include")
    if(_home_triton_crt)
        list(APPEND _cuda_crt_hints ${_home_triton_crt})
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; spec=importlib.util.find_spec('tensorrt_libs'); print(pathlib.Path(spec.origin).parent if spec and spec.origin else '')"
        OUTPUT_VARIABLE PY_TENSORRT_LIB_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PY_TENSORRT_LIB_DIR)
        list(APPEND _trt_lib_hints "${PY_TENSORRT_LIB_DIR}")
    endif()
endif()

set(TRT_LIBS "")
set(ASTRO_HAS_TENSORRT OFF)
set(ASTRO_COMMONS_RPATH "")

if(ENABLE_TENSORRT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${_trt_inc_hints} PATH_SUFFIXES include)
    find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.11 libnvinfer.so.10 HINTS ${_trt_lib_hints} PATH_SUFFIXES lib lib64)
    find_library(TENSORRT_PLUGIN_LIBRARY NAMES nvinfer_plugin libnvinfer_plugin.so.11 libnvinfer_plugin.so.10 HINTS ${_trt_lib_hints} PATH_SUFFIXES lib lib64)
    find_path(CUDA_RUNTIME_INCLUDE_DIR cuda_runtime_api.h HINTS ${_cuda_inc_hints} PATH_SUFFIXES include)
    if(CUDA_RUNTIME_INCLUDE_DIR)
        list(APPEND _cuda_crt_hints "${CUDA_RUNTIME_INCLUDE_DIR}")
    endif()
    find_path(CUDA_CRT_INCLUDE_DIR crt/host_defines.h HINTS ${_cuda_crt_hints} PATH_SUFFIXES include)
    find_library(CUDART_LIBRARY NAMES cudart libcudart.so.12 libcudart.so HINTS ${_cuda_lib_hints} PATH_SUFFIXES lib lib64)

    if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY AND CUDA_RUNTIME_INCLUDE_DIR AND CUDART_LIBRARY)
        message(STATUS "Found TensorRT: ${TENSORRT_LIBRARY}")
        include_directories(${TENSORRT_INCLUDE_DIR} ${CUDA_RUNTIME_INCLUDE_DIR})
        if(CUDA_CRT_INCLUDE_DIR AND NOT CUDA_CRT_INCLUDE_DIR STREQUAL CUDA_RUNTIME_INCLUDE_DIR)
            include_directories(${CUDA_CRT_INCLUDE_DIR})
        endif()
        set(TRT_LIBS ${TENSORRT_LIBRARY} ${CUDART_LIBRARY})
        if(TENSORRT_PLUGIN_LIBRARY)
            list(APPEND TRT_LIBS ${TENSORRT_PLUGIN_LIBRARY})
        endif()
        set(ASTRO_HAS_TENSORRT ON)
        get_filename_component(_trt_lib_dir "${TENSORRT_LIBRARY}" DIRECTORY)
        get_filename_component(_cudart_lib_dir "${CUDART_LIBRARY}" DIRECTORY)
        list(APPEND ASTRO_COMMONS_RPATH "${_trt_lib_dir}" "${_cudart_lib_dir}")
    else()
        message(STATUS "TensorRT not found; building without TensorRT support.")
    endif()
endif()

# Intel OpenVINO Runtime (iGPU, NPU, CPU)
option(ENABLE_OPENVINO "Enable Intel OpenVINO backend when OpenVINO Runtime is found" ON)
set(OPENVINO_ROOT "" CACHE PATH "Intel OpenVINO root directory")
set(ASTRO_HAS_OPENVINO OFF)
set(_ov_rpath_dirs "")

if(ENABLE_OPENVINO)
    set(_ov_hints "")
    if(OPENVINO_ROOT)
        list(APPEND _ov_hints "${OPENVINO_ROOT}/runtime/cmake" "${OPENVINO_ROOT}/cmake")
    endif()
    foreach(_ov_env OPENVINO_ROOT INTEL_OPENVINO_DIR)
        if(DEFINED ENV{${_ov_env}} AND NOT "$ENV{${_ov_env}}" STREQUAL "")
            list(APPEND _ov_hints "$ENV{${_ov_env}}/runtime/cmake" "$ENV{${_ov_env}}/cmake")
        endif()
    endforeach()
    file(GLOB _ov_sys_dirs
        "/opt/intel/openvino*/runtime/cmake"
        "/opt/intel/openvino*/cmake"
        "/usr/lib/x86_64-linux-gnu/cmake/openvino*"
        "/usr/lib/aarch64-linux-gnu/cmake/openvino*"
        "/usr/lib/cmake/openvino*"
        "/usr/local/runtime/cmake"
    )
    if(_ov_sys_dirs)
        list(APPEND _ov_hints ${_ov_sys_dirs})
    endif()
    if(Python3_Interpreter_FOUND)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; spec=importlib.util.find_spec('openvino'); print(pathlib.Path(spec.origin).parent / 'cmake' if spec and spec.origin else '')"
            OUTPUT_VARIABLE PY_OV_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(PY_OV_CMAKE_DIR AND EXISTS "${PY_OV_CMAKE_DIR}/OpenVINOConfig.cmake")
            list(APPEND _ov_hints "${PY_OV_CMAKE_DIR}")
        endif()
    endif()
    foreach(_py_env CONDA_PREFIX VIRTUAL_ENV)
        if(DEFINED ENV{${_py_env}} AND NOT "$ENV{${_py_env}}" STREQUAL "")
            file(GLOB _venv_ov "$ENV{${_py_env}}/lib/python*/site-packages/openvino/cmake")
            if(_venv_ov)
                list(APPEND _ov_hints ${_venv_ov})
            endif()
        endif()
    endforeach()
    if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
        file(GLOB _home_ov "$ENV{HOME}/.cache/astro_ov/venv/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/.cache/astro_bench/venv/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/.local/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/miniconda3/envs/*/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/miniforge3/envs/*/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/mambaforge/envs/*/lib/python*/site-packages/openvino/cmake"
                           "$ENV{HOME}/anaconda3/envs/*/lib/python*/site-packages/openvino/cmake")
        if(_home_ov)
            list(APPEND _ov_hints ${_home_ov})
        endif()
    endif()

    find_package(OpenVINO QUIET COMPONENTS Runtime HINTS ${_ov_hints})
    if(OpenVINO_FOUND AND TARGET openvino::runtime)
        set(ASTRO_HAS_OPENVINO ON)
        message(STATUS "Found OpenVINO Runtime ${OpenVINO_VERSION} (${OpenVINO_DIR})")
        foreach(_tgt openvino::runtime TBB::tbb)
            if(TARGET ${_tgt})
                get_target_property(_cfgs ${_tgt} IMPORTED_CONFIGURATIONS)
                set(_loc "")
                if(_cfgs)
                    foreach(_c ${_cfgs})
                        if(NOT _loc)
                            get_target_property(_loc ${_tgt} "IMPORTED_LOCATION_${_c}")
                        endif()
                    endforeach()
                endif()
                if(NOT _loc)
                    get_target_property(_loc ${_tgt} IMPORTED_LOCATION)
                endif()
                if(_loc)
                    get_filename_component(_lib_dir "${_loc}" DIRECTORY)
                    list(APPEND _ov_rpath_dirs "${_lib_dir}")
                    list(APPEND ASTRO_COMMONS_RPATH "${_lib_dir}")
                endif()
            endif()
        endforeach()
    else()
        message(STATUS "OpenVINO Runtime not found; building without OpenVINO support.")
    endif()
endif()

# NVRTC + CUDA driver for runtime-compiled letterbox/mask kernels
set(ASTRO_HAS_CUDA_PREPROCESS OFF)
if(ASTRO_HAS_TENSORRT)
    find_path(NVRTC_INCLUDE_DIR nvrtc.h HINTS ${_cuda_inc_hints} PATH_SUFFIXES include)
    find_library(NVRTC_LIBRARY NAMES nvrtc libnvrtc.so.12 libnvrtc.so.11.2 libnvrtc.so.11 HINTS ${_cuda_lib_hints} PATH_SUFFIXES lib lib64)
    find_path(CUDA_DRIVER_INCLUDE_DIR cuda.h HINTS ${_cuda_inc_hints} PATH_SUFFIXES include)
    find_library(CUDA_DRIVER_LIBRARY
        NAMES cuda libcuda.so.1
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib/aarch64-linux-gnu/tegra
              /usr/local/cuda/lib64 /usr/local/cuda/lib64/stubs
    )
    if(NVRTC_INCLUDE_DIR AND NVRTC_LIBRARY AND CUDA_DRIVER_INCLUDE_DIR AND CUDA_DRIVER_LIBRARY)
        set(ASTRO_HAS_CUDA_PREPROCESS ON)
        get_filename_component(_nvrtc_dir "${NVRTC_LIBRARY}" DIRECTORY)
        list(APPEND ASTRO_COMMONS_RPATH "${_nvrtc_dir}")
    endif()
endif()

if(ASTRO_COMMONS_RPATH)
    list(REMOVE_DUPLICATES ASTRO_COMMONS_RPATH)
endif()
set(ASTRO_COMMONS_RPATH "${ASTRO_COMMONS_RPATH}" PARENT_SCOPE)
set(ASTRO_HAS_TENSORRT "${ASTRO_HAS_TENSORRT}" PARENT_SCOPE)
set(ASTRO_HAS_CUDA_PREPROCESS "${ASTRO_HAS_CUDA_PREPROCESS}" PARENT_SCOPE)
set(ASTRO_HAS_OPENVINO "${ASTRO_HAS_OPENVINO}" PARENT_SCOPE)

set(_kernel_src ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_kernels.cu)
set(_kernel_hdr ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_kernels_src.hpp)
add_custom_command(
    OUTPUT ${_kernel_hdr}
    COMMAND ${CMAKE_COMMAND} -DIN=${_kernel_src} -DOUT=${_kernel_hdr} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/pack_kernels.cmake
    DEPENDS ${_kernel_src} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/pack_kernels.cmake
    COMMENT "Packing CUDA kernel source"
)

add_library(astro_commons STATIC
    src/cpu_prep_ops.cpp
    src/gpu_prep_ops.cpp
    src/infer_engine.cpp
    src/yolo_decoder.cpp
    src/byte_tracker.cpp
    ${_kernel_hdr}
)
target_include_directories(astro_commons
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS}
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated
)
find_package(Threads REQUIRED)
target_link_libraries(astro_commons PUBLIC ${OpenCV_LIBS} ${TRT_LIBS} Threads::Threads)

if(ASTRO_HAS_TENSORRT)
    target_compile_definitions(astro_commons PUBLIC HAS_TENSORRT=1)
endif()
if(ASTRO_HAS_OPENVINO)
    target_compile_definitions(astro_commons PUBLIC HAS_OPENVINO=1)
    target_link_libraries(astro_commons PUBLIC openvino::runtime)
    if(UNIX AND NOT APPLE AND _ov_rpath_dirs)
        list(REMOVE_DUPLICATES _ov_rpath_dirs)
        foreach(_dir ${_ov_rpath_dirs})
            target_link_options(astro_commons PUBLIC "-Wl,-rpath-link,${_dir}")
        endforeach()
    endif()
endif()
if(ASTRO_HAS_CUDA_PREPROCESS)
    target_compile_definitions(astro_commons PUBLIC HAS_CUDA_PREPROCESS=1)
    target_include_directories(astro_commons PRIVATE ${NVRTC_INCLUDE_DIR} ${CUDA_DRIVER_INCLUDE_DIR})
    target_link_libraries(astro_commons PUBLIC ${NVRTC_LIBRARY} ${CUDA_DRIVER_LIBRARY})
endif()
