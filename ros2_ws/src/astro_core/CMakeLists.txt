# ASTROxCORE — shared C++ perception library (engine, CUDA preprocessing, decoding, tracking, app loop).
# Not built on its own: ASTROxOPTIMIZE (desktop) and ASTROxDEPLOYMENT (Jetson) add it with
#   add_subdirectory(../ASTROxCORE core)   then link   astro_core
# and set ASTRO_CORE_RPATH as the BUILD_RPATH of their executable.

# 📦 OpenCV (Core, Imgproc, Videoio, Highgui, Dnn)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui dnn)
message(STATUS "Found OpenCV: ${OpenCV_VERSION} at ${OpenCV_INCLUDE_DIRS}")

# ⚡ NVIDIA TensorRT + CUDA runtime
option(ENABLE_TENSORRT "Enable TensorRT backend when headers/libs are found" ON)
set(TENSORRT_ROOT "" CACHE PATH "TensorRT SDK root containing include/ and lib*/")
set(CUDA_RUNTIME_ROOT "" CACHE PATH "CUDA runtime root containing include/ and lib*/")

set(_tensorrt_include_hints
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
    /usr/local/cuda/include
    /usr/include
)
set(_tensorrt_lib_hints
    /usr/lib/x86_64-linux-gnu
    /usr/lib/aarch64-linux-gnu
    /usr/local/cuda/lib64
    /usr/lib
)
set(_cuda_include_hints /usr/local/cuda/include /usr/include)
set(_cuda_lib_hints /usr/local/cuda/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
set(_cuda_crt_include_hints /usr/local/cuda/include /usr/include)

if(TENSORRT_ROOT)
    list(APPEND _tensorrt_include_hints "${TENSORRT_ROOT}/include")
    list(APPEND _tensorrt_lib_hints "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64")
endif()
if(DEFINED ENV{TENSORRT_ROOT} AND NOT "$ENV{TENSORRT_ROOT}" STREQUAL "")
    list(APPEND _tensorrt_include_hints "$ENV{TENSORRT_ROOT}/include")
    list(APPEND _tensorrt_lib_hints "$ENV{TENSORRT_ROOT}/lib" "$ENV{TENSORRT_ROOT}/lib64")
endif()

if(CUDA_RUNTIME_ROOT)
    list(APPEND _cuda_include_hints "${CUDA_RUNTIME_ROOT}/include")
    list(APPEND _cuda_lib_hints "${CUDA_RUNTIME_ROOT}/lib" "${CUDA_RUNTIME_ROOT}/lib64")
    list(APPEND _cuda_crt_include_hints "${CUDA_RUNTIME_ROOT}/include")
endif()
if(DEFINED ENV{CUDA_RUNTIME_ROOT} AND NOT "$ENV{CUDA_RUNTIME_ROOT}" STREQUAL "")
    list(APPEND _cuda_include_hints "$ENV{CUDA_RUNTIME_ROOT}/include")
    list(APPEND _cuda_lib_hints "$ENV{CUDA_RUNTIME_ROOT}/lib" "$ENV{CUDA_RUNTIME_ROOT}/lib64")
    list(APPEND _cuda_crt_include_hints "$ENV{CUDA_RUNTIME_ROOT}/include")
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; spec=importlib.util.find_spec('tensorrt_libs'); print(pathlib.Path(spec.origin).parent if spec and spec.origin else '')"
        OUTPUT_VARIABLE PY_TENSORRT_LIB_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PY_TENSORRT_LIB_DIR)
        list(APPEND _tensorrt_lib_hints "${PY_TENSORRT_LIB_DIR}")
    endif()

    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; parent=importlib.util.find_spec('nvidia'); spec=importlib.util.find_spec('nvidia.cuda_runtime') if parent else None; print(pathlib.Path(spec.origin).parent if spec and spec.origin else '')"
        OUTPUT_VARIABLE PY_CUDA_RUNTIME_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; parent=importlib.util.find_spec('nvidia'); spec=importlib.util.find_spec('nvidia.cuda_nvrtc') if parent else None; print(pathlib.Path(spec.origin).parent if spec and spec.origin else '')"
        OUTPUT_VARIABLE PY_CUDA_NVRTC_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PY_CUDA_NVRTC_DIR)
        list(APPEND _cuda_include_hints "${PY_CUDA_NVRTC_DIR}/include")
        list(APPEND _cuda_lib_hints "${PY_CUDA_NVRTC_DIR}/lib")
    endif()

    if(PY_CUDA_RUNTIME_DIR)
        list(APPEND _cuda_include_hints "${PY_CUDA_RUNTIME_DIR}/include")
        list(APPEND _cuda_lib_hints "${PY_CUDA_RUNTIME_DIR}/lib")
        list(APPEND _cuda_crt_include_hints "${PY_CUDA_RUNTIME_DIR}/include")
    endif()

    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import importlib.util,pathlib; spec=importlib.util.find_spec('triton'); print(pathlib.Path(spec.origin).parent / 'backends' / 'nvidia' / 'include' if spec and spec.origin else '')"
        OUTPUT_VARIABLE PY_TRITON_NVIDIA_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(PY_TRITON_NVIDIA_INCLUDE_DIR)
        list(APPEND _cuda_crt_include_hints "${PY_TRITON_NVIDIA_INCLUDE_DIR}")
    endif()
endif()

set(TRT_LIBS "")

if(ENABLE_TENSORRT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS ${_tensorrt_include_hints}
        PATH_SUFFIXES include
    )

    find_library(TENSORRT_LIBRARY
        NAMES nvinfer libnvinfer.so.11 libnvinfer.so.10
        HINTS ${_tensorrt_lib_hints}
        PATH_SUFFIXES lib lib64
    )

    find_library(TENSORRT_PLUGIN_LIBRARY
        NAMES nvinfer_plugin libnvinfer_plugin.so.11 libnvinfer_plugin.so.10
        HINTS ${_tensorrt_lib_hints}
        PATH_SUFFIXES lib lib64
    )

    find_path(CUDA_RUNTIME_INCLUDE_DIR cuda_runtime_api.h
        HINTS ${_cuda_include_hints}
        PATH_SUFFIXES include
    )

    if(CUDA_RUNTIME_INCLUDE_DIR)
        list(APPEND _cuda_crt_include_hints "${CUDA_RUNTIME_INCLUDE_DIR}")
    endif()

    find_path(CUDA_CRT_INCLUDE_DIR crt/host_defines.h
        HINTS ${_cuda_crt_include_hints}
        PATH_SUFFIXES include
    )

    find_library(CUDART_LIBRARY
        NAMES cudart libcudart.so.12 libcudart.so
        HINTS ${_cuda_lib_hints}
        PATH_SUFFIXES lib lib64
    )

    if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY AND CUDA_RUNTIME_INCLUDE_DIR AND CUDART_LIBRARY)
        message(STATUS "Found TensorRT headers: ${TENSORRT_INCLUDE_DIR}")
        message(STATUS "Found TensorRT library: ${TENSORRT_LIBRARY}")
        message(STATUS "Found CUDA runtime include: ${CUDA_RUNTIME_INCLUDE_DIR}")
        message(STATUS "Found CUDA runtime library: ${CUDART_LIBRARY}")
        if(CUDA_CRT_INCLUDE_DIR AND NOT CUDA_CRT_INCLUDE_DIR STREQUAL CUDA_RUNTIME_INCLUDE_DIR)
            message(STATUS "Found CUDA CRT include compatibility path: ${CUDA_CRT_INCLUDE_DIR}")
        endif()
        if(TENSORRT_PLUGIN_LIBRARY)
            message(STATUS "Found TensorRT plugin library: ${TENSORRT_PLUGIN_LIBRARY}")
        endif()

        add_compile_definitions(HAS_TENSORRT=1)
        include_directories(${TENSORRT_INCLUDE_DIR} ${CUDA_RUNTIME_INCLUDE_DIR})
        if(CUDA_CRT_INCLUDE_DIR AND NOT CUDA_CRT_INCLUDE_DIR STREQUAL CUDA_RUNTIME_INCLUDE_DIR)
            include_directories(${CUDA_CRT_INCLUDE_DIR})
        endif()

        set(TRT_LIBS ${TENSORRT_LIBRARY} ${CUDART_LIBRARY})
        set(ASTRO_HAS_TENSORRT ON)
        if(TENSORRT_PLUGIN_LIBRARY)
            list(APPEND TRT_LIBS ${TENSORRT_PLUGIN_LIBRARY})
        endif()

        get_filename_component(_trt_lib_dir "${TENSORRT_LIBRARY}" DIRECTORY)
        get_filename_component(_cudart_lib_dir "${CUDART_LIBRARY}" DIRECTORY)
        set(ASTRO_CORE_RPATH "${_trt_lib_dir};${_cudart_lib_dir}")
    else()
        message(WARNING
            "TensorRT requested but incomplete dependencies were found.\n"
            "  TENSORRT_INCLUDE_DIR   = ${TENSORRT_INCLUDE_DIR}\n"
            "  TENSORRT_LIBRARY       = ${TENSORRT_LIBRARY}\n"
            "  CUDA_RUNTIME_INCLUDE   = ${CUDA_RUNTIME_INCLUDE_DIR}\n"
            "  CUDA_CRT_INCLUDE_DIR   = ${CUDA_CRT_INCLUDE_DIR}\n"
            "  CUDART_LIBRARY         = ${CUDART_LIBRARY}\n"
            "Building with OpenCV ONNX backend fallback.\n"
            "You can pass -DTENSORRT_ROOT=/path/to/TensorRT and -DCUDA_RUNTIME_ROOT=/path/to/CUDA."
        )
    endif()
endif()

# ⚙️ NVRTC + CUDA driver API for the GPU preprocessing kernels (compiled at runtime -> no nvcc needed)
set(ASTRO_HAS_CUDA_PREPROCESS OFF)
if(ASTRO_HAS_TENSORRT)
    find_path(NVRTC_INCLUDE_DIR nvrtc.h HINTS ${_cuda_include_hints} PATH_SUFFIXES include)
    find_library(NVRTC_LIBRARY
        NAMES nvrtc libnvrtc.so.12 libnvrtc.so.11.2 libnvrtc.so.11
        HINTS ${_cuda_lib_hints}
        PATH_SUFFIXES lib lib64
    )
    find_path(CUDA_DRIVER_INCLUDE_DIR cuda.h HINTS ${_cuda_include_hints} PATH_SUFFIXES include)
    find_library(CUDA_DRIVER_LIBRARY
        NAMES cuda libcuda.so.1
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib/aarch64-linux-gnu/tegra
              /usr/local/cuda/lib64 /usr/local/cuda/lib64/stubs
    )
    if(NVRTC_INCLUDE_DIR AND NVRTC_LIBRARY AND CUDA_DRIVER_INCLUDE_DIR AND CUDA_DRIVER_LIBRARY)
        set(ASTRO_HAS_CUDA_PREPROCESS ON)
        message(STATUS "Found NVRTC: ${NVRTC_LIBRARY}")
        message(STATUS "Found CUDA driver: ${CUDA_DRIVER_LIBRARY}")
        get_filename_component(_nvrtc_lib_dir "${NVRTC_LIBRARY}" DIRECTORY)
        list(APPEND ASTRO_CORE_RPATH "${_nvrtc_lib_dir}")
    else()
        message(WARNING "NVRTC or the CUDA driver library not found: GPU preprocessing disabled (CPU fallback).\n"
                        "  NVRTC_INCLUDE_DIR=${NVRTC_INCLUDE_DIR} NVRTC_LIBRARY=${NVRTC_LIBRARY}\n"
                        "  CUDA_DRIVER_INCLUDE_DIR=${CUDA_DRIVER_INCLUDE_DIR} CUDA_DRIVER_LIBRARY=${CUDA_DRIVER_LIBRARY}")
    endif()
endif()
set(ASTRO_CORE_RPATH "${ASTRO_CORE_RPATH}" PARENT_SCOPE)
set(ASTRO_HAS_TENSORRT "${ASTRO_HAS_TENSORRT}" PARENT_SCOPE)
set(ASTRO_HAS_CUDA_PREPROCESS "${ASTRO_HAS_CUDA_PREPROCESS}" PARENT_SCOPE)

# 🔬 CUDA kernel source embedded as a string (compiled by NVRTC when the app starts)
set(_kernel_src ${CMAKE_CURRENT_SOURCE_DIR}/src/astro_cuda_kernels.cu)
set(_kernel_hdr ${CMAKE_CURRENT_BINARY_DIR}/generated/astro_cuda_kernels_embedded.hpp)
add_custom_command(
    OUTPUT ${_kernel_hdr}
    COMMAND ${CMAKE_COMMAND} -DIN=${_kernel_src} -DOUT=${_kernel_hdr} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
    DEPENDS ${_kernel_src} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
    COMMENT "Embedding CUDA kernels for NVRTC"
)

# 🏛️ Target Static Library
add_library(astro_core STATIC
    src/astro_preprocessor.cpp
    src/astro_gpu_preprocessor.cpp
    src/astro_engine.cpp
    src/astro_postprocessor.cpp
    src/astro_bytetrack.cpp
    src/astro_app.cpp
    ${_kernel_hdr}
)
target_include_directories(astro_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS}
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated
)
find_package(Threads REQUIRED)
target_link_libraries(astro_core PUBLIC ${OpenCV_LIBS} ${TRT_LIBS} Threads::Threads)
if(ASTRO_HAS_CUDA_PREPROCESS)
    target_compile_definitions(astro_core PUBLIC HAS_CUDA_PREPROCESS=1)
    target_include_directories(astro_core PRIVATE ${NVRTC_INCLUDE_DIR} ${CUDA_DRIVER_INCLUDE_DIR})
    target_link_libraries(astro_core PUBLIC ${NVRTC_LIBRARY} ${CUDA_DRIVER_LIBRARY})
endif()
