#pragma once

// Step 7 dispatcher: picks a configuration of the templated kernel in
// 09_autotune.cuh based on the problem size. Host code only.
//
// The choices come from the autotune sweep on the L40S (142 SMs),
// results/tune.txt, 2026-12-04:
//
//   size   best config               % of cuBLAS
//    256   32x32x16  t4x4 w16x32      95%
//    512   32x32x16  t4x4 w16x32      83%
//   1024   64x64x16  t8x4 w32x32      91%
//   2048   128x128x8 t8x8 w64x32      77%
//   4096   128x128x8 t8x8 w64x32      89%
//
// What decides it is how many blocks the tile size produces compared with
// the number of SMs: the biggest tile that still gives every SM work wins.
// So the thresholds are on the number of output elements (M * N), placed
// halfway between measured sizes. On a GPU with a very different SM count,
// rerun build/gemm_autotune and update them.

#include "09_autotune.cuh"

namespace autotune {

inline void launch_best(int M, int N, int K, float* A, float* B, float* C) {
  const long long outputs = 1LL * M * N;

  if (outputs < 768LL * 768) {
    // Small: 32x32 block tiles, so even a 512x512 C gives 256 blocks.
    launch<32, 32, 16, 4, 4, 16, 32>(M, N, K, A, B, C);
  } else if (outputs < 1536LL * 1536) {
    // Medium: 64x64 block tiles (256 blocks at 1024).
    launch<64, 64, 16, 8, 4, 32, 32>(M, N, K, A, B, C);
  } else {
    // Large: 128x128 block tiles, most reuse per load.
    launch<128, 128, 8, 8, 8, 64, 32>(M, N, K, A, B, C);
  }
}

}  // namespace autotune
