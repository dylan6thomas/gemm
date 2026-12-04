# GEMM optimization

Hand-written CUDA GEMM kernels, one optimization step at a time, benchmarked against cuBLAS. See [docs/description.md](docs/description.md) for the roadmap.

## Get a GPU node

```bash
srun --partition=gpuq --gres=gpu:2 --cpus-per-task=4 --mem=64G --time=01:00:00 --pty bash
module load cuda/12   # not cuda/12.3: that module is broken on the GPU nodes
nvidia-smi   # check which GPU you got
```

## Build

```bash
cmake -B build
cmake --build build
```

This builds for the GPU on the current node, so run it on the GPU node.

## Test and benchmark

```bash
./build/gemm                        # every kernel at the default sizes
./build/gemm --kernel 01            # only kernels whose name starts with "01"
./build/gemm --sizes 17,100,1024    # pick sizes (square, M = N = K)
./build/gemm --no-bench             # correctness only, no timing
./build/gemm --csv results.csv      # also save results as CSV
```

Each kernel is checked against cuBLAS first. It is timed only if it passes. If it fails, the harness prints how many elements are wrong and the first bad one. C is filled with NaN before each run, so elements the kernel never writes show up as failures.

## Autotune (step 7)

```bash
./build/gemm_autotune                                  # all configs, sizes 256–4096
./build/gemm_autotune --sizes 1024,4096 --only t8x8    # subset
./build/gemm_autotune --csv results/tune.csv 2>&1 | tee results/tune.txt
```

Runs every configuration of `src/kernels/09_autotune.cuh` listed in `kConfigs` in [src/autotune.cu](src/autotune.cu). It prints each one's registers, shared memory and occupancy, then the time and % of cuBLAS per size, and the fastest configuration per size. Add a configuration by adding one `CFG(...)` line; an invalid combination fails to compile.

### Dispatcher

`09_autotuned` in the main harness is `autotune::launch_best` in [src/kernels/09_dispatch.cuh](src/kernels/09_dispatch.cuh). It picks a configuration by the number of outputs (M × N):

| M × N         | Config (block, thread tile, warp tile) |
|---------------|----------------------------------------|
| < 768²        | 32×32×16, t4×4, w16×32                 |
| < 1536²       | 64×64×16, t8×4, w32×32                 |
| otherwise     | 128×128×8, t8×8, w64×32                |

The thresholds come from the sweep on the L40S (142 SMs) in `results/tune.txt`. The best tile is the largest one that still gives every SM work, so the cutoffs depend on the SM count. On a different GPU, rerun the tuner and update the thresholds:

```bash
./build/gemm_autotune --csv results/tune.csv 2>&1 | tee results/tune.txt
# edit src/kernels/09_dispatch.cuh, rebuild, then check it:
./build/gemm --kernel 09 2>&1 | tee results/09.txt
```

`09_autotune_128` is a single fixed configuration (128×128×8, t8×8, w32×64, the same as 08), kept for comparison.

## Results so far (L40S)

GFLOP/s and % of cuBLAS, from `results/01_09.txt`:

| Kernel              | 1024           | 4096           |
|---------------------|----------------|----------------|
| cuBLAS              | 33814          | 40205          |
| 01_naive            | 1242 (3.7%)    | 1332 (3.3%)    |
| 02_coalesced        | 5343 (15.8%)   | 5253 (13.1%)   |
| 03_shared           | 7032 (20.8%)   | 7295 (18.1%)   |
| 04_1d_blocktile     | 17240 (51.0%)  | 19234 (47.8%)  |
| 05_2d_blocktile     | 9665 (28.6%)   | 24123 (60.0%)  |
| 06_vectorized       | 12892 (38.1%)  | 32971 (82.0%)  |
| 07_double_buffer    | 15436 (45.6%)  | 34699 (86.3%)  |
| 08_warptile         | 16906 (50.0%)  | 34536 (85.9%)  |
| 09_autotuned        | 29582 (87.5%)  | 35562 (88.5%)  |

2048 is the weak size (~76%): with 128×128 tiles it makes 256 blocks for 142 SMs, so the second wave leaves SMs idle.

## Profile

```bash
scripts/profile.sh 01_naive         # Nsight Compute, size 2048
scripts/profile.sh 01_naive 1024
```

The report is saved to `profiles/`. Open it with `ncu-ui`, or print it in the terminal with `ncu --import profiles/<file>.ncu-rep --page details`.

## Adding a kernel step

1. Create `src/kernels/NN_name.cuh` with your kernel and a `launch(M, N, K, A, B, C)` function, inside its own namespace. Copy [src/kernels/01_naive.cuh](src/kernels/01_naive.cuh) as a template.
2. In [src/kernels.cuh](src/kernels.cuh), include the file and add one line to `kKernels`.

## Layout

```
src/main.cu          harness: data setup, cuBLAS reference, checking, timing
src/autotune.cu      step 7 tuner: sweeps configurations of 09_autotune.cuh
src/bench.cuh        helpers shared by both: random fill, cuBLAS call, timing, checking
src/common.cuh       CUDA_CHECK / CUBLAS_CHECK and the launcher signature
src/kernels.cuh      list of registered kernels
src/kernels/         one file per optimization step (you write these)
  09_autotune.cuh    templated kernel (Config<BM, BN, BK, WM, WN, TM, TN>)
  09_dispatch.cuh    launch_best: picks a config by problem size
scripts/profile.sh   Nsight Compute wrapper
results/             saved runs (.txt from tee, .csv from --csv)
docs/                roadmap and the block-tiling explainers
```
