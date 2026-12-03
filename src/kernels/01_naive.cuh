#pragma once

#include "../common.cuh"

// Step 1: naive kernel. Each thread computes one element of C.
//
// Each step lives in its own namespace so names like TILE_WIDTH and
// MatMulKernel don't clash between steps. (A #define would ignore the
// namespace, so tile sizes are constexpr.)
namespace naive {

constexpr int TILE_WIDTH = 16;

// MatMul Kernal
// __global__ indicates cuda kernel
__global__ void MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int row = TILE_WIDTH * blockIdx.x + tx;
  int col = TILE_WIDTH * blockIdx.y + ty;

  if (row < width && col < width) {

    float Pval = 0;

    for (int k = 0; k < width; ++k){
      float Mdelement = Md[row*width + k];
      float Ndelement = Nd[k*width + col];
      Pval += Mdelement * Ndelement;
    }
    Pd[row*width + col] = Pval;

  }
}

// Launcher called by the harness. This kernel is square-only for now
// (M == N == K), so only M is used.
inline void launch(int M, int N, int K, float* A, float* B, float* C) {
  int width = M;
  int rounded_width = ((width + TILE_WIDTH - 1) / TILE_WIDTH) * TILE_WIDTH;

  dim3 dimGrid(rounded_width/TILE_WIDTH, rounded_width/TILE_WIDTH);
  dim3 dimBlock(TILE_WIDTH,TILE_WIDTH);

  MatMulKernel<<<dimGrid, dimBlock>>>(A, B, C, width);
}

}  // namespace naive
