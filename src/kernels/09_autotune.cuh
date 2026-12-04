#pragma once

#include "../common.cuh"
#include <cuda_pipeline.h>


namespace autotune {

// Tile sizes for one kernel configuration. C (M x N) = A (M x K) * B (K x N).
//   BM, BN: rows / cols of C computed by one block (block tile)
//   BK:     how far along K each phase goes (width of the A tile, height of the B tile)
//   WM, WN: rows / cols of C computed by one warp (warp tile)
//   TM, TN: rows / cols of C computed by one thread (thread tile)
template <int BM_, int BN_, int BK_, int WM_, int WN_, int TM_, int TN_>
struct Config {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_, TM = TM_, TN = TN_;
  static constexpr int THREADS_X = BN / TN;
  static constexpr int THREADS_Y = BM / TM;
  static constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
  static constexpr int to_load_A = BM*BK / NUM_THREADS; // floats of each tile per thread
  static constexpr int to_load_B = BK*BN / NUM_THREADS; // floats of each tile per thread
  static constexpr int A_REGS = to_load_A / 4;              // float4s of A each thread holds across the compute

  static_assert(BM * BK % NUM_THREADS == 0, "...");
  static_assert(to_load_A % 4 == 0 && to_load_B % 4 == 0, "each thread loads whole float4s");
  static_assert(to_load_A >= 4 && to_load_B >= 4, "must load at least 4 params for float 4");
  static_assert(BM % WM == 0 && BN % WN == 0, "Block dims must be divisible by warp dims");
  static_assert((WM / TM) * (WN / TN) == 32, "exactly one thread ber tile lane");
  static_assert((BM / WM) * (BN / WN) * 32 == NUM_THREADS, "exactly one warp tile per warp");
};


// Step 1 for A: fetch this thread's share of K-tile `t` of A into registers.
// Only issues the global loads; nothing waits until the values are first used
// (in store_A, after the compute). Every path fills Md_reg, so store_A is the
// only place that writes A to shared memory.
template <typename C>
__device__ __forceinline__ void load_A_regs(const float* Md, int width, int t, int tid,
                                            float4* Md_reg) {
  #pragma unroll
  for (int i = 0; i < C::to_load_A; i += 4){
    int element_num = tid*C::to_load_A+i;

    int M_tile_row = element_num / C::BK;
    int M_tile_col = element_num % C::BK;

    int Md_row = blockIdx.y * C::BM + M_tile_row;
    int Md_col = (t*C::BK + M_tile_col);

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
template <typename C>
__device__ __forceinline__ void store_A(float* M_buf, int tid, const float4* Md_reg) {
  #pragma unroll
  for (int i = 0; i < C::to_load_A; i += 4){
    int element_num = tid*C::to_load_A+i;

    int M_tile_row = element_num / C::BK;
    int M_tile_col = element_num % C::BK;

    int transposed_element_num = M_tile_col * C::BM + M_tile_row;

    float4 v = Md_reg[i / 4];
    M_buf[transposed_element_num + C::BM * 0] = v.x;
    M_buf[transposed_element_num + C::BM * 1] = v.y;
    M_buf[transposed_element_num + C::BM * 2] = v.z;
    M_buf[transposed_element_num + C::BM * 3] = v.w;
  }
}

// B: issue async copies for K-tile `t` of B straight into one buffer
// (no transpose, so cp.async can copy 16 bytes at a time).
template <typename C>
__device__ __forceinline__ void load_B_async(float* N_buf, const float* Nd,
                                             int width, int t, int tid) {
  #pragma unroll
  for (int i = 0; i < C::to_load_B; i += 4){
    int element_num = tid*C::to_load_B+i;

    int N_tile_row = element_num / C::BN;
    int N_tile_col = element_num % C::BN;

    int Nd_row = (t * C::BK + N_tile_row);
    int Nd_col = blockIdx.x * C::BN + N_tile_col;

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
template <typename C>
__device__ __forceinline__ void compute_tile(const float* M_buf, const float* N_buf,
                                             float* acc, int thread_row, int thread_col) {
  float M_vals[C::TM] = {0.0f};
  float N_vals[C::TN] = {0.0f};

  for (int k = 0; k < C::BK; ++k){
    #pragma unroll
    for (int i = 0; i < C::TM; i += 4){
      reinterpret_cast<float4*>(&M_vals[i])[0] = reinterpret_cast<const float4*>(&M_buf[k * C::BM + (thread_row * C::TM + i)])[0];
    }
    #pragma unroll
    for (int j = 0; j < C::TN; j += 4){
        reinterpret_cast<float4*>(&N_vals[j])[0] = reinterpret_cast<const float4*>(&N_buf[k * C::BN + (thread_col * C::TN + j)])[0];
    }
    #pragma unroll
    for (int i = 0; i < C::TM; ++i){
      #pragma unroll
      for (int j = 0; j < C::TN; ++j){
        acc[i*C::TN + j] += M_vals[i] * N_vals[j];
      }
    }
  }
}

// MatMul Kernal
// __global__ indicates cuda kernel
template <typename C>
__global__ void __launch_bounds__(C::NUM_THREADS) MatMulKernel(float* Md, float* Nd, float* Pd, int width){
  int tx = threadIdx.x;

  // Transposed M_tile
  __align__(16) __shared__ float M_tile[2][C::BK*C::BM];
  __align__(16) __shared__ float N_tile[2][C::BK*C::BN];

  int buffer_index = 0;

  int block_tiles = (width + C::BK - 1) / C::BK;

  int tid = tx;

  float acc[C::TM * C::TN] = {0.0f};

  int warp_id = tid / 32;
  int lane = tid % 32;

  int warp_row = warp_id / (C::BN / C::WN);
  int warp_col = warp_id % (C::BN / C::WN);

  int lane_row = lane / (C::WN / C::TN);
  int lane_col = lane % (C::WN / C::TN);

  int thread_row = warp_row * (C::WM / C::TM) + lane_row;
  int thread_col = warp_col * (C::WN / C::TN) + lane_col;

  // A's next tile, held in registers while the current tile is computed.
  float4 Md_reg[C::A_REGS];

  // Prologue: tile 0 into buffer 0. Nothing to overlap with yet, so A is
  // fetched and stored right away.
  load_A_regs<C>(Md, width, 0, tid, Md_reg);
  load_B_async<C>(N_tile[0], Nd, width, 0, tid);
  __pipeline_commit();
  store_A<C>(M_tile[0], tid, Md_reg);

  buffer_index = 1;

  for (int t = 1; t < block_tiles; ++t){

    // Tile t-1 is complete in buffer 1-buffer_index: its cp.async copies have
    // landed (wait) and every thread's A stores are visible (sync). The sync
    // also means everyone has finished computing on buffer_index last time,
    // so it is safe to overwrite it now.
    __pipeline_wait_prior(0);
    __syncthreads();

    // Start fetching tile t: A into registers, B straight into shared.
    load_A_regs<C>(Md, width, t, tid, Md_reg);
    load_B_async<C>(N_tile[buffer_index], Nd, width, t, tid);
    __pipeline_commit();

    // Compute tile t-1 while those loads are in flight.
    compute_tile<C>(M_tile[1 - buffer_index], N_tile[1 - buffer_index], acc, thread_row, thread_col);

    // First use of Md_reg: waits here only if A hasn't arrived yet.
    store_A<C>(M_tile[buffer_index], tid, Md_reg);

    buffer_index = 1 - buffer_index;
  }

  __pipeline_wait_prior(0);
  __syncthreads();

  compute_tile<C>(M_tile[1 - buffer_index], N_tile[1 - buffer_index], acc, thread_row, thread_col);

  #pragma unroll
  for (int i = 0; i < C::TM; ++i){
    #pragma unroll
    for (int j = 0; j < C::TN; ++j){
      int Pd_row = blockIdx.y * C::BM + thread_row * C::TM + i;
      int Pd_col = blockIdx.x * C::BN + thread_col * C::TN + j;
      if (Pd_row < width && Pd_col < width) {
        Pd[(Pd_row) * width + Pd_col] = acc[i*C::TN + j];
      }
    }
  }
}

// Launcher called by the harness. This kernel is square-only for now
// (M == N == K), so only M is used.
template <int BM, int BN, int BK, int TM, int TN, int WM, int WN>
inline void launch(int M, int N, int K, float* A, float* B, float* C) {

  using Cfg = Config<BM, BN, BK, WM, WN, TM, TN>;

  int width = M;

  dim3 dimGrid((width + BN - 1) / BN, (width + BM - 1) / BM);
  dim3 dimBlock(Cfg::NUM_THREADS);

  MatMulKernel<Cfg><<<dimGrid, dimBlock>>>(A, B, C, width);
}

}  // namespace autotune
