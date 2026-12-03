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
src/common.cuh       CUDA_CHECK / CUBLAS_CHECK and the launcher signature
src/kernels.cuh      list of registered kernels
src/kernels/         one file per optimization step (you write these)
scripts/profile.sh   Nsight Compute wrapper
```
