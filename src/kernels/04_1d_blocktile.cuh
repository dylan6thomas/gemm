#pragma once

#include "../common.cuh"


namespace blocktile_1d {

// Tile sizes. C (M x N) = A (M x K) * B (K x N).
constexpr int BM = 64;  // rows of C computed by one block (block tile height)
constexpr int BN = 64;  // cols of C computed by one block (block tile width)
constexpr int BK = 8;   // how far along K each phase goes (width of the A tile, height of the B tile)
constexpr int TM = 8;   // rows of C computed by one thread (thread tile height)

// Threads per block: one per column of the block tile (x), and one per
// band of TM rows (y). 64 x 8 = 512 threads.
constexpr int THREADS_X = BN;
constexpr int THREADS_Y = BM / TM;
constexpr int NUM_THREADS = THREADS_X * THREADS_Y;

// The loads give each thread exactly one element of each shared tile, so the
// tiles must have exactly NUM_THREADS elements. Change a size and this checks it.
static_assert(BM * BK == NUM_THREADS, "A tile must have one element per thread");
static_assert(BK * BN == NUM_THREADS, "B tile must have one element per thread");

// MatMul Kernal
// __global__ indicates cuda kernel
__global__ void MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  __shared__ float M_tile[BM*BK];
  __shared__ float N_tile[BK*BN];

  int block_tiles = (width + BK - 1) / BK;

  int tid = ty * THREADS_X + tx;
  int M_tile_row = tid / BK;
  int M_tile_col = tid % BK;

  int N_tile_row = tid / BN;
  int N_tile_col = tid % BN;

  float acc[TM] = {0.0f};

  for (int t = 0; t < block_tiles; ++t){

    int Md_row = blockIdx.y * BM + M_tile_row;
    int Md_col = t*BK + M_tile_col;
    if (Md_row < width && Md_col < width) {
      M_tile[tid] = Md[(Md_row) * width + Md_col];
    }
    else{
      M_tile[tid] = 0;
    }

    int Nd_row = t * BK + N_tile_row;
    int Nd_col = blockIdx.x * BN + N_tile_col;
    if (Nd_row < width && Nd_col < width) {
      N_tile[tid] = Nd[(Nd_row) * width + Nd_col];
    }
    else{
      N_tile[tid] = 0;
    }

    __syncthreads();

    for (int k = 0; k < BK; ++k){
      float Ndelement = N_tile[k*BN + tx];
      #pragma unroll
      for (int i = 0; i < TM; ++i){
        float Mdelement = M_tile[(ty*TM+i)*BK + k];
        acc[i] += Mdelement * Ndelement;
      }
    }

    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < TM; ++i){
    int Pd_row = blockIdx.y * BM + ty * TM + i;
    int Pd_col = blockIdx.x * BN + tx;
    if (Pd_row < width && Pd_col < width) {
      Pd[(Pd_row) * width + Pd_col] = acc[i];
    }
  }
}

// Launcher called by the harness. This kernel is square-only for now
// (M == N == K), so only M is used.
inline void launch(int M, int N, int K, float* A, float* B, float* C) {
  int width = M;

  dim3 dimGrid((width + BN - 1) / BN, (width + BM - 1) / BM);
  dim3 dimBlock(THREADS_X, THREADS_Y);

  MatMulKernel<<<dimGrid, dimBlock>>>(A, B, C, width);
}

}  // namespace blocktile_1d
