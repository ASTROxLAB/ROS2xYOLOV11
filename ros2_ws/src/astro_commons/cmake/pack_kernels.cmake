# Turn src/cuda_kernels.cu into a raw string literal header for NVRTC.
file(READ "${IN}" _src)
file(WRITE "${OUT}" "// Auto-generated from src/cuda_kernels.cu.\n#pragma once\nstatic const char kCudaKernelSrc[] = R\"CUDAKERNELS(\n${_src})CUDAKERNELS\";\n")
