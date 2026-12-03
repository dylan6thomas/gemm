#pragma once

#include <cstdio>
#include <cstdlib>

#include <cublas_v2.h>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: CUDA_CHECK(cudaMalloc(...));
#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err_ = (call);                                                \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__,        \
              __LINE__, cudaGetErrorString(err_), #call);                     \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

#define CUBLAS_CHECK(call)                                                    \
  do {                                                                        \
    cublasStatus_t st_ = (call);                                              \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error at %s:%d: %s\n  in: %s\n", __FILE__,      \
              __LINE__, cublasGetStatusString(st_), #call);                   \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// The interface every kernel step exposes to the harness.
//
//   C (M x N) = A (M x K) * B (K x N)
//
// All matrices are row-major and already on the device. The launcher only
// picks the grid/block sizes and launches; the harness handles memory,
// checking and timing.
using GemmLaunchFn = void (*)(int M, int N, int K, float* A, float* B,
                              float* C);
