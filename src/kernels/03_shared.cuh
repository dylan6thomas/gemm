#pragma once

#include "../common.cuh"


namespace shared {

constexpr int TILE_WIDTH = 16;

// MatMul Kernal
// __global__ indicates cuda kernel
__global__ void MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  __shared__ float M_tile[TILE_WIDTH*TILE_WIDTH];
  __shared__ float N_tile[TILE_WIDTH*TILE_WIDTH];

  int row = TILE_WIDTH * blockIdx.y + ty;
  int col = TILE_WIDTH * blockIdx.x + tx;

  int block_tiles = (width + TILE_WIDTH - 1) / TILE_WIDTH;

  float Pval = 0;

  for (int t = 0; t < block_tiles; ++t){

    if (row < width && TILE_WIDTH*t + tx < width) {
      M_tile[ty * TILE_WIDTH + tx] = Md[row*width + TILE_WIDTH*t + tx];
    }
    else{
      M_tile[ty * TILE_WIDTH + tx] = 0;
    }

    if (col < width && TILE_WIDTH*t + ty < width) {
      N_tile[ty*TILE_WIDTH + tx] = Nd[(TILE_WIDTH*t + ty)*width + col];
    }
    else{
      N_tile[ty*TILE_WIDTH + tx] = 0;
    }

    __syncthreads();

    for (int k = 0; k < TILE_WIDTH; ++k){
      float Mdelement = M_tile[ty*TILE_WIDTH + k];
      float Ndelement = N_tile[k*TILE_WIDTH + tx];
      Pval += Mdelement * Ndelement;
    }

    __syncthreads();
  }

  if (row < width && col < width) {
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

}  // namespace shared
