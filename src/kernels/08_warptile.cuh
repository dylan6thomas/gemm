#pragma once

#include "../common.cuh"
#include <cuda_pipeline.h>


namespace warptile {

// Tile sizes. C (M x N) = A (M x K) * B (K x N).
constexpr int BM = 128;  // rows of C computed by one block (block tile height)
constexpr int BN = 128;  // cols of C computed by one block (block tile width)
constexpr int BK = 8;   // how far along K each phase goes (width of the A tile, height of the B tile)
constexpr int TM = 8;   // rows of C computed by one thread (thread tile height)
constexpr int TN = 8;   // cols of C computed by one thread (thread tile width)

constexpr int WM = 32;
constexpr int WN = 64;

constexpr int THREADS_X = BN / TN;
constexpr int THREADS_Y = BM / TM;
constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
constexpr int to_load = BM * BK / NUM_THREADS;   // floats of each tile per thread
constexpr int A_REGS = to_load / 4;              // float4s of A each thread holds across the compute

static_assert(BM * BK % NUM_THREADS == 0, "...");
static_assert(BK * BN == BM * BK, "A and B tiles must be the same size for one to_load");
static_assert(to_load % 4 == 0, "each thread loads whole float4s");
static_assert(BM % WM == 0 && BN % WN == 0, "Block dims must be divisible by warp dims");
static_assert((WM / TM) * (WN / TN) == 32, "exactly one thread ber tile lane");
static_assert((BM / WM) * (BN / WN) * 32 == NUM_THREADS, "exactly one warp tile per warp");


// Step 1 for A: fetch this thread's share of K-tile `t` of A into registers.
// Only issues the global loads; nothing waits until the values are first used
// (in store_A, after the compute). Every path fills Md_reg, so store_A is the
// only place that writes A to shared memory.
__device__ __forceinline__ void load_A_regs(const float* Md, int width, int t, int tid,
                                            float4* Md_reg) {
  #pragma unroll
  for (int i = 0; i < to_load; i += 4){
    int element_num = tid*to_load+i;

    int M_tile_row = element_num / BK;
    int M_tile_col = element_num % BK;

    int Md_row = blockIdx.y * BM + M_tile_row;
    int Md_col = (t*BK + M_tile_col);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (Md_row < width && Md_col < width && width % 4 == 0) {
      v = reinterpret_cast<const float4*>(&Md[(Md_row) * width + Md_col])[0];
    }
    else if (Md_row < width && Md_col < width) {
      const float* row = &Md[(Md_row) * width];
      if (Md_col + 0 < width) v.x = row[Md_col + 0];
      if (Md_col + 1 < width) v.y = row[Md_col + 1];
      if (Md_col + 2 < width) v.z = row[Md_col + 2];
      if (Md_col + 3 < width) v.w = row[Md_col + 3];
    }
    Md_reg[i / 4] = v;
  }
}

// Step 2 for A: write the registers from load_A_regs into one buffer,
// transposed (column c of the A tile becomes row c of M_buf).
__device__ __forceinline__ void store_A(float* M_buf, int tid, const float4* Md_reg) {
  #pragma unroll
  for (int i = 0; i < to_load; i += 4){
    int element_num = tid*to_load+i;

    int M_tile_row = element_num / BK;
    int M_tile_col = element_num % BK;

    int transposed_element_num = M_tile_col * BM + M_tile_row;

    float4 v = Md_reg[i / 4];
    M_buf[transposed_element_num + BM * 0] = v.x;
    M_buf[transposed_element_num + BM * 1] = v.y;
    M_buf[transposed_element_num + BM * 2] = v.z;
    M_buf[transposed_element_num + BM * 3] = v.w;
  }
}

// B: issue async copies for K-tile `t` of B straight into one buffer
// (no transpose, so cp.async can copy 16 bytes at a time).
__device__ __forceinline__ void load_B_async(float* N_buf, const float* Nd,
                                             int width, int t, int tid) {
  #pragma unroll
  for (int i = 0; i < to_load; i += 4){
    int element_num = tid*to_load+i;

    int N_tile_row = element_num / BN;
    int N_tile_col = element_num % BN;

    int Nd_row = (t * BK + N_tile_row);
    int Nd_col = blockIdx.x * BN + N_tile_col;

    if (Nd_row < width && Nd_col < width && width % 4 == 0) {
      __pipeline_memcpy_async(&N_buf[element_num], &Nd[(Nd_row) * width + Nd_col], sizeof(float4), 0);
    }
    else if (Nd_row < width && Nd_col < width) {
      for (int j = 0; j < 4; ++j){
        if (Nd_col + j < width) {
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

  int warp_id = tid / 32;
  int lane = tid % 32;

  int warp_row = warp_id / (BN / WN);
  int warp_col = warp_id % (BN / WN);

  int lane_row = lane / (WN / TN);
  int lane_col = lane % (WN / TN);

  int thread_row = warp_row * (WM / TM) + lane_row;
  int thread_col = warp_col * (WN / TN) + lane_col;

  // A's next tile, held in registers while the current tile is computed.
  float4 Md_reg[A_REGS];

  // Prologue: tile 0 into buffer 0. Nothing to overlap with yet, so A is
  // fetched and stored right away.
  load_A_regs(Md, width, 0, tid, Md_reg);
  load_B_async(N_tile[0], Nd, width, 0, tid);
  __pipeline_commit();
  store_A(M_tile[0], tid, Md_reg);

  buffer_index = 1;

  for (int t = 1; t < block_tiles; ++t){

    // Tile t-1 is complete in buffer 1-buffer_index: its cp.async copies have
    // landed (wait) and every thread's A stores are visible (sync). The sync
    // also means everyone has finished computing on buffer_index last time,
    // so it is safe to overwrite it now.
    __pipeline_wait_prior(0);
    __syncthreads();

    // Start fetching tile t: A into registers, B straight into shared.
    load_A_regs(Md, width, t, tid, Md_reg);
    load_B_async(N_tile[buffer_index], Nd, width, t, tid);
    __pipeline_commit();

    // Compute tile t-1 while those loads are in flight.
    compute_tile(M_tile[1 - buffer_index], N_tile[1 - buffer_index], acc, thread_row, thread_col);

    // First use of Md_reg: waits here only if A hasn't arrived yet.
    store_A(M_tile[buffer_index], tid, Md_reg);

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

}  // namespace warptile
