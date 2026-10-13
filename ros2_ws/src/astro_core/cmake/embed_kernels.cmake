# Turns src/astro_cuda_kernels.cu into a C++ header with the source as a raw string literal.
file(READ "${IN}" _src)
file(WRITE "${OUT}" "// Generated from astro_cuda_kernels.cu by cmake/embed_kernels.cmake. Do not edit.\n#pragma once\nstatic const char kAstroCudaKernels[] = R\"ASTROKERNELS(\n${_src})ASTROKERNELS\";\n")
