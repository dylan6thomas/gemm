cmake_minimum_required(VERSION 3.24)

# "native" compiles for the GPU in the machine you build on, so configure on a
# GPU node. On the login node, pass an explicit one, e.g.
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gemm LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(gemm src/main.cu)
target_link_libraries(gemm PRIVATE CUDA::cublas)
# -lineinfo lets Nsight Compute map metrics back to your source lines.
target_compile_options(gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Step 7 tuner: sweeps the configurations listed in src/autotune.cu.
add_executable(gemm_autotune src/autotune.cu)
target_link_libraries(gemm_autotune PRIVATE CUDA::cublas)
target_compile_options(gemm_autotune PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
