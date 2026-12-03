# GEMM Optimization Steps

Each step is its own kernel file. For every step:

1. Benchmark it.
2. Profile it.
3. Write two or three sentences on why it got faster before moving on.

> **Note:** The "% of cuBLAS" targets are approximate FP32 figures from public write-ups. Your numbers will vary by GPU.

## Overview

| # | Step | Target (% of cuBLAS) |
|---|------|----------------------|
| 1 | [Naive kernel](#1-naive-kernel) | ~1–5% |
| 2 | [Coalesced memory access](#2-coalesced-memory-access) | ~5–10% |
| 3 | [Shared-memory tiling](#3-shared-memory-tiling) | ~10–15% |
| 4 | [Register blocking](#4-register-blocking) | ~35–70% |
| 5 | [Vectorized loads](#5-vectorized-loads) | ~70–80% |
| 6 | [Double buffering and async copy](#6-double-buffering-and-async-copy) | ~80–85% |
| 7 | [Warp tiling and autotuning](#7-warp-tiling-and-autotuning) | ~85–95% |
| 8 | [Tensor cores (FP16/BF16)](#8-tensor-cores-fp16bf16) | 50–70% of half-precision cuBLAS |

---

## 1. Naive kernel

**Target:** ~1–5% of cuBLAS

Each thread computes one element of C with a loop over K.

- **What you learn:** Thread/block indexing, and why going to global memory for every multiply-add is slow.
- **Checkpoint:** Correct at all test sizes; Nsight shows it is memory-bound.

## 2. Coalesced memory access

**Target:** ~5–10% of cuBLAS

Remap threads so neighbors in a warp read neighboring addresses.

- **What you learn:** Memory coalescing and transactions per request.
- **Checkpoint:** Global load efficiency in Nsight rises sharply.

## 3. Shared-memory tiling

**Target:** ~10–15% of cuBLAS

Each block loads a tile of A and B into shared memory, syncs, and reuses it.

- **What you learn:** `__shared__`, `__syncthreads()`, arithmetic intensity, and data reuse.
- **Checkpoint:** Global memory traffic drops by roughly the tile size.

## 4. Register blocking

**Target:** ~35–70% of cuBLAS

Each thread computes a strip (1D) and then a small tile such as 8×8 (2D) of outputs kept in registers.

- **What you learn:** Register reuse, instruction-level parallelism, and the occupancy-vs-registers trade-off.
- **Checkpoint:** The biggest single jump; the kernel starts becoming compute-bound.

## 5. Vectorized loads

**Target:** ~70–80% of cuBLAS

Load with `float4` (128-bit), and transpose the A tile in shared memory so reads are contiguous.

- **What you learn:** Vectorized memory instructions and shared-memory bank conflicts.
- **Checkpoint:** Fewer load instructions and no bank-conflict warnings in Nsight.

## 6. Double buffering and async copy

**Target:** ~80–85% of cuBLAS

Load the next tile while computing on the current one, using `cp.async` on Ampere or later.

- **What you learn:** Software pipelining and hiding memory latency.
- **Checkpoint:** Fewer "long scoreboard" stalls.

## 7. Warp tiling and autotuning

**Target:** ~85–95% of cuBLAS

Organize work at the warp level, then sweep tile sizes and thread counts for each problem size.

- **What you learn:** The thread → warp → block hierarchy, and why the best configuration depends on the shape.
- **Checkpoint:** Within reach of cuBLAS on large square matrices.

## 8. Tensor cores (FP16/BF16)

**Target:** 50–70% of half-precision cuBLAS is a strong result

Rewrite the inner loop with WMMA, then raw `mma.sync` PTX. Compare against cuBLAS in half precision, which is a new and much higher baseline.

- **What you learn:** The matrix units that dominate modern GPU throughput, and fragment layouts.
- **Checkpoint:** Several times faster than your best FP32 kernel.

---

## Stretch goals

Once all eight steps work:

- Try Hopper features (TMA, `wgmma`) on an H100.
- Write the same kernel in Triton and compare effort and speed.
- Add a fused epilogue (bias + activation) like real LLM kernels do.
