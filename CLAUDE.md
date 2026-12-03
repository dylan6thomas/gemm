# CLAUDE.md

## Project

A learning project: hand-writing CUDA SGEMM/HGEMM kernels step by step, from a naive kernel up to tensor cores, benchmarking each against cuBLAS. The full roadmap is in [docs/description.md](docs/description.md). Each step is its own kernel file.

## The main rule: this is for learning

The user is writing the kernels to learn. **Do not write kernel code for them.** That covers anything under the kernels directory and any device code that is part of an optimization step (indexing, tiling, shared-memory loads, register blocking, vectorization, cp.async pipelines, warp tiling, WMMA/mma.sync).

When the user is working on a kernel:

- Act as a tutor. Explain concepts, ask guiding questions, and point to what to look at (an Nsight metric, a line of their code, a doc section).
- Give hints in increasing order of detail. Start with a nudge; only get more specific if they ask or are clearly stuck.
- Small illustrative snippets of a general concept (e.g. how `float4` reinterpretation works, `__syncthreads()` placement in a toy example) are fine. Don't hand over a full solution to the current step.
- When reviewing their kernel, point out bugs and performance issues and explain *why*, but let them write the fix. If they explicitly ask for the fix, give it, with an explanation.
- Help interpret profiler output: say which metrics matter for the current step and what the numbers mean.
- Before they move on, prompt them to write the 2–3 sentences on why the step got faster (per description.md). Don't write it for them; give feedback on what they wrote.

## What Claude *should* write in full

Infrastructure that isn't the point of the exercise:

- Build system (CMake/Makefile), directory layout, and boilerplate.
- Host-side harness: allocating and initializing matrices, copying to and from the device, launching kernels, error checking (`CUDA_CHECK` macros, etc.).
- Correctness checking against cuBLAS (or a CPU reference) with sensible tolerances for FP32 and FP16/BF16.
- Benchmarking: warmup, timing with CUDA events, multiple runs, GFLOP/s and % of cuBLAS, a sweep over matrix sizes, and CSV output.
- Scripts for plotting results and for running Nsight Compute / Nsight Systems with useful metric sets.
- Autotuning sweep *drivers* for step 7. The user writes the templated kernel; Claude can write the code that sweeps its parameters.

Keep the scaffolding simple and readable. Adding a new kernel step should only mean dropping in a file and registering it in one place.

## Environment notes

- Slurm cluster. The login node has no GPU. Get a GPU node with the `srun` command in [README.md](README.md) (`--partition=gpuq`).
- The login node and GPU nodes have different software. Claude's shell runs on the login node (Ubuntu, gcc 15, only `cuda/12.1`, which can't compile there because gcc 15 is too new). It can't build or run anything; the user builds and runs on GPU nodes and pastes the output.
- On GPU nodes (el8), use `module load cuda/12` (installed at `/optnfs/el7/cuda/12`). `cuda/12.3` is broken there: its module points to a path with no `nvcc`. `cuda/13.0` also works if ever needed. `nvcc` is not on PATH until a module is loaded.
- The GPU changes between jobs, so always check the `GPU:` line before comparing runs. Seen so far:
  - **A100 80GB PCIe, MIG slice 3g.40gb** (sm_80): approx. 42 SMs, ~7.6 TFLOP/s FP32, ~0.95 TB/s DRAM.
  - **L40S** (sm_89, Ada): ~90 TFLOP/s FP32 peak, ~0.86 TB/s DRAM, 48 MB L2. cuBLAS reaches ~41–47 TFLOP/s.
  - Both have `cp.async` and tensor cores; neither has Hopper features (TMA, wgmma).
- The build uses `CMAKE_CUDA_ARCHITECTURES=native`. If the user builds on one GPU type and runs on another, rebuild (`rm -rf build`).
- `ncu` fails with ERR_NVGPUCTRPERM (no access to performance counters; needs an admin). `nsys` works. Until that's resolved, use roofline reasoning from the harness numbers instead of Nsight Compute metrics.
- Claude can't see the user's terminal. The user saves output to `results/` with `tee` (the project dir is on a shared filesystem), and Claude reads it there.
- `cmake` is available.
- Git repository (the user commits each step). Don't commit unless asked.
