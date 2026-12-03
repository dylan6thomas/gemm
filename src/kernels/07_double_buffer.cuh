#pragma once

#include "../common.cuh"
#include <cuda_pipeline.h>


namespace double_buffer {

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


// Issue async copies for K-tile `t` of A (transposed) and B into one buffer.
// M_buf / N_buf point at a single buffer, e.g. M_tile[b] / N_tile[b].
__device__ __forceinline__ void load_tiles(float* M_buf, float* N_buf,
                                           const float* Md, const float* Nd,
                                           int width, int t, int tid) {
  for (int i = 0; i < to_load; i += 4){
    int element_num = tid*to_load+i;

    int M_tile_row = element_num / BK;
    int M_tile_col = element_num % BK;

    int transposed_element_num = M_tile_col * BM + M_tile_row;

    int Md_row = blockIdx.y * BM + M_tile_row;
    int Md_col = (t*BK + M_tile_col);

    if (Md_row < width && Md_col < width) {
      for (int j = 0; j < 4; ++j){
        if (Md_row < width && Md_col + j < width) {
          __pipeline_memcpy_async(&M_buf[transposed_element_num + BM * j], &Md[(Md_row) * width + Md_col + j], sizeof(float), 0);
        }
        else {
          M_buf[transposed_element_num + BM * j] = 0;
        }
      }
    }
    else{
      M_buf[transposed_element_num + BM * 0] = 0;
      M_buf[transposed_element_num + BM * 1] = 0;
      M_buf[transposed_element_num + BM * 2] = 0;
      M_buf[transposed_element_num + BM * 3] = 0;
    }

    int N_tile_row = element_num / BN;
    int N_tile_col = element_num % BN;

    int Nd_row = (t * BK + N_tile_row);
    int Nd_col = blockIdx.x * BN + N_tile_col;

    if (Nd_row < width && Nd_col < width && width % 4 == 0) {
      __pipeline_memcpy_async(&N_buf[element_num], &Nd[(Nd_row) * width + Nd_col], sizeof(float4), 0);
    }
    else if (Nd_row < width && Nd_col < width) {
      for (int j = 0; j < 4; ++j){
        if (Nd_row < width && Nd_col + j < width) {
          __pipeline_memcpy_async(&N_buf[element_num + j], &Nd[(Nd_row) * width + Nd_col + j], sizeof(float), 0);
        }
        else {
          N_buf[element_num + j] = 0;
        }
      }
    }
    else{
      N_buf[element_num+0] = 0;
      N_buf[element_num+1] = 0;
      N_buf[element_num+2] = 0;
      N_buf[element_num+3] = 0;
    }
  }
}

// Accumulate one K-tile's contribution (from one buffer) into this thread's
// TM x TN outputs. Must be inlined so `acc` stays in registers.
__device__ __forceinline__ void compute_tile(const float* M_buf, const float* N_buf,
                                             float* acc, int thread_row, int thread_col) {
  float M_vals[TM] = {0.0f};
  float N_vals[TN] = {0.0f};

  for (int k = 0; k < BK; ++k){
    #pragma unroll
    for (int i = 0; i < TM; i += 4){
      reinterpret_cast<float4*>(&M_vals[i])[0] = reinterpret_cast<const float4*>(&M_buf[k * BM + (thread_row * TM + i)])[0];
    }
    #pragma unroll
    for (int j = 0; j < TN; j += 4){
        reinterpret_cast<float4*>(&N_vals[j])[0] = reinterpret_cast<const float4*>(&N_buf[k * BN + (thread_col * TN + j)])[0];
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i){
      #pragma unroll
      for (int j = 0; j < TN; ++j){
        acc[i*TN + j] += M_vals[i] * N_vals[j];
      }
    }
  }
}

// MatMul Kernal
// __global__ indicates cuda kernel
__global__ void MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;

  // Transposed M_tile
  __align__(16) __shared__ float M_tile[2][BK*BM];
  __align__(16) __shared__ float N_tile[2][BK*BN];

  int buffer_index = 0;

  int block_tiles = (width + BK - 1) / BK;

  int tid = tx;

  float acc[TM * TN] = {0.0f};

  int thread_row = tid / THREADS_X;
  int thread_col = tid % THREADS_X;

  load_tiles(M_tile[buffer_index], N_tile[buffer_index], Md, Nd, width, 0, tid);

  __pipeline_commit();

  buffer_index = 1;

  for (int t = 1; t < block_tiles; ++t){

    __pipeline_wait_prior(0);
    __syncthreads();

    load_tiles(M_tile[buffer_index], N_tile[buffer_index], Md, Nd, width, t, tid);

    __pipeline_commit();

    compute_tile(M_tile[1 - buffer_index], N_tile[1 - buffer_index], acc, thread_row, thread_col);

    buffer_index = 1 - buffer_index;
  }

  __pipeline_wait_prior(0);
  __syncthreads();

  compute_tile(M_tile[1 - buffer_index], N_tile[1 - buffer_index], acc, thread_row, thread_col);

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

}  // namespace double_buffer
