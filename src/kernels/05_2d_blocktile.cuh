#pragma once

#include "../common.cuh"


namespace blocktile_2d {

// Tile sizes. C (M x N) = A (M x K) * B (K x N).
constexpr int BM = 128;  // rows of C computed by one block (block tile height)
constexpr int BN = 128;  // cols of C computed by one block (block tile width)
constexpr int BK = 8;   // how far along K each phase goes (width of the A tile, height of the B tile)
constexpr int TM = 8;   // rows of C computed by one thread (thread tile height)
constexpr int TN = 8;   // cols of C computed by one thread (thread tile width)

constexpr int THREADS_X = BN / TN;
constexpr int THREADS_Y = BM / TM;
constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
constexpr int to_load = BM * BK / NUM_THREADS;

static_assert(BM * BK % NUM_THREADS == 0, "...");
static_assert(BK * BN == BM * BK, "A and B tiles must be the same size for one to_load");


// MatMul Kernal
// __global__ indicates cuda kernel
__global__ void MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;

  __shared__ float M_tile[BM*BK];
  __shared__ float N_tile[BK*BN];


  int block_tiles = (width + BK - 1) / BK;

  int tid = tx;

  float acc[TM * TN] = {0.0f};

  int thread_row = tid / THREADS_X;
  int thread_col = tid % THREADS_X;

  for (int t = 0; t < block_tiles; ++t){
    for (int i = 0; i < to_load; ++i){
      int element_num = tid*to_load+i;

      int M_tile_row = element_num / BK;
      int M_tile_col = element_num % BK;

      int Md_row = blockIdx.y * BM + M_tile_row;
      int Md_col = (t*BK + M_tile_col);

      if (Md_row < width && Md_col < width) {
        M_tile[element_num] = Md[(Md_row) * width + Md_col];
      }
      else{
        M_tile[element_num] = 0;
      }

      int N_tile_row = element_num / BN;
      int N_tile_col = element_num % BN;

      int Nd_row = (t * BK + N_tile_row);
      int Nd_col = blockIdx.x * BN + N_tile_col;
      if (Nd_row < width && Nd_col < width) {
        N_tile[element_num] = Nd[(Nd_row) * width + Nd_col];
      }
      else{
        N_tile[element_num] = 0;
      }
    }

    __syncthreads();

    float M_vals[TM] = {0.0f};
    float N_vals[TN] = {0.0f};

    for (int k = 0; k < BK; ++k){
      #pragma unroll
      for (int i = 0; i < TM; ++i){
        M_vals[i] = M_tile[(thread_row * TM + i) * BK + k];
      }
      #pragma unroll
      for (int j = 0; j < TN; ++j){
          N_vals[j] = N_tile[k * BN + (thread_col * TN + j)];
          
      }
      #pragma unroll
      for (int i = 0; i < TM; ++i){
        #pragma unroll
        for (int j = 0; j < TN; ++j){
          acc[i*TN + j] += M_vals[i] * N_vals[j];
        }
      }
    }

    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < TM; ++i){
    #pragma unroll
    for (int j = 0; j < TN; ++j){
      int Pd_row = blockIdx.y * BM + thread_row * TM + i;
      int Pd_col = blockIdx.x * BN + thread_col * TN + j;
      if (Pd_row < width && Pd_col < width) {
        Pd[(Pd_row) * width + Pd_col] = acc[i*TN + j];
      }
    }
  }
}

// Launcher called by the harness. This kernel is square-only for now
// (M == N == K), so only M is used.
inline void launch(int M, int N, int K, float* A, float* B, float* C) {
  int width = M;

  dim3 dimGrid((width + BN - 1) / BN, (width + BM - 1) / BM);
  dim3 dimBlock(NUM_THREADS);

  MatMulKernel<<<dimGrid, dimBlock>>>(A, B, C, width);
}

}  // namespace blocktile_2d
