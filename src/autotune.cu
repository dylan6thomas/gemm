// Autotuning sweep for the templated kernel in kernels/09_autotune.cuh.
//
// For each matrix size, runs every configuration in kConfigs below, checks it
// against cuBLAS, times it, and reports the fastest per size. Also prints each
// configuration's registers, shared memory and occupancy, which usually
// explain why one shape wins at a given size.
//
//   ./build/gemm_autotune                          default sizes
//   ./build/gemm_autotune --sizes 1024,4096        custom sizes (square)
//   ./build/gemm_autotune --only t8x8              configs whose name contains "t8x8"
//   ./build/gemm_autotune --csv results/tune.csv   also write every result as CSV

#include <cstring>
#include <string>
#include <vector>

#include "bench.cuh"
#include "kernels/09_autotune.cuh"

struct TuneEntry {
  const char* name;
  int BM, BN, BK, TM, TN, WM, WN;
  int threads;
  GemmLaunchFn launch;
  const void* kernel;  // the instantiated __global__ function, for register/occupancy queries
};

// One line per configuration. Arguments are in autotune::launch order:
// block tile (BM, BN, BK), thread tile (TM, TN), warp tile (WM, WN).
// An invalid combination fails to compile with the static_assert from Config.
#define CFG(BM, BN, BK, TM, TN, WM, WN)                                        \
  TuneEntry {                                                                  \
    #BM "x" #BN "x" #BK " t" #TM "x" #TN " w" #WM "x" #WN, BM, BN, BK, TM, TN, \
        WM, WN, (BM / TM) * (BN / TN),                                         \
        &autotune::launch<BM, BN, BK, TM, TN, WM, WN>,                         \
        (const void*)&autotune::MatMulKernel<                                  \
            autotune::Config<BM, BN, BK, WM, WN, TM, TN>>                      \
  }

// Set to 1 once 09_autotune.cuh no longer requires BM == BN (i.e. the
// "BK * BN == BM * BK" static_assert is gone and A and B each use their own
// to_load). Until then these would fail to compile.
#define TUNE_RECTANGULAR 1

static const TuneEntry kConfigs[] = {
    // 128 x 128 block tiles: most work per block, fewest blocks.
    CFG(128, 128, 8, 8, 8, 32, 64),   // = 08_warptile
    CFG(128, 128, 8, 8, 8, 64, 32),
    CFG(128, 128, 16, 8, 8, 32, 64),
    CFG(128, 128, 16, 8, 8, 64, 32),
    CFG(128, 128, 16, 8, 4, 32, 32),  // 512 threads, smaller thread tile
    // 64 x 64 block tiles: 4x as many blocks, better for mid sizes.
    CFG(64, 64, 8, 8, 8, 32, 64),
    CFG(64, 64, 8, 8, 8, 64, 32),
    CFG(64, 64, 16, 8, 8, 32, 64),
    CFG(64, 64, 8, 8, 4, 32, 32),
    CFG(64, 64, 16, 8, 4, 32, 32),
    CFG(64, 64, 16, 4, 4, 32, 16),    // 4x4 thread tiles: fewer registers
    CFG(64, 64, 16, 4, 4, 16, 32),
    // 32 x 32 block tiles: for small matrices.
    CFG(32, 32, 16, 4, 4, 16, 32),
#if TUNE_RECTANGULAR
    // Rectangular block tiles.
    CFG(128, 64, 8, 8, 8, 64, 32),
    CFG(128, 64, 16, 8, 8, 64, 32),
    CFG(64, 128, 8, 8, 8, 32, 64),
    CFG(64, 128, 16, 8, 8, 32, 64),
#endif
};

struct Options {
  std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
  std::string only;
  std::string csv_path;
};

static void usage(const char* prog) {
  printf("usage: %s [--sizes N,N,...] [--only SUBSTRING] [--csv FILE]\n\nconfigs:\n",
         prog);
  for (const auto& c : kConfigs) printf("  %s\n", c.name);
}

static Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        usage(argv[0]);
        exit(1);
      }
      return argv[++i];
    };
    if (a == "--sizes") {
      opt.sizes = parse_sizes(next());
    } else if (a == "--only") {
      opt.only = next();
    } else if (a == "--csv") {
      opt.csv_path = next();
    } else {
      usage(argv[0]);
      exit(a == "--help" || a == "-h" ? 0 : 1);
    }
  }
  return opt;
}

int main(int argc, char** argv) {
  Options opt = parse_args(argc, argv);

  std::vector<const TuneEntry*> configs;
  for (const auto& c : kConfigs)
    if (opt.only.empty() || std::strstr(c.name, opt.only.c_str())) configs.push_back(&c);
  if (configs.empty()) {
    fprintf(stderr, "no config matches '%s'\n", opt.only.c_str());
    usage(argv[0]);
    return 1;
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s (sm_%d%d), %d SMs, %d threads and %d registers per SM\n\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.maxThreadsPerMultiProcessor, prop.regsPerMultiprocessor);

  // Resources per configuration. Blocks/SM is what the hardware can actually
  // fit at once given registers, shared memory and threads.
  printf("%-26s %7s %5s %8s %9s %9s\n", "config", "threads", "regs", "smem",
         "blocks/SM", "occupancy");
  for (const auto* c : configs) {
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, c->kernel));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, c->kernel,
                                                             c->threads, 0));
    printf("%-26s %7d %5d %7zuK %9d %8.0f%%\n", c->name, c->threads,
           attr.numRegs, attr.sharedSizeBytes / 1024, blocks,
           100.0 * blocks * c->threads / prop.maxThreadsPerMultiProcessor);
  }
  printf("\n");

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  FILE* csv = nullptr;
  if (!opt.csv_path.empty()) {
    csv = fopen(opt.csv_path.c_str(), "w");
    if (!csv) {
      perror(opt.csv_path.c_str());
      return 1;
    }
    fprintf(csv,
            "gpu,config,BM,BN,BK,TM,TN,WM,WN,threads,size,correct,ms,gflops,"
            "pct_cublas\n");
  }

  struct Best {
    int size;
    const TuneEntry* cfg;
    double gflops, pct;
  };
  std::vector<Best> bests;

  for (int n : opt.sizes) {
    const int M = n, N = n, K = n;

    std::vector<float> hA(size_t(M) * K), hB(size_t(K) * N);
    std::vector<float> hC(size_t(M) * N), hRef(size_t(M) * N);
    fill_random(hA, 1);
    fill_random(hB, 2);

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, hC.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, hRef.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    cublas_sgemm(handle, M, N, K, dA, dB, dRef);
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    float cublas_ms = time_ms([&] { cublas_sgemm(handle, M, N, K, dA, dB, dRef); });

    printf("size %d: cuBLAS %.3f ms, %.1f GFLOP/s\n", n, cublas_ms,
           gflops(M, N, K, cublas_ms));
    printf("  %-26s %-6s %10s %10s %9s\n", "config", "check", "ms", "GFLOP/s",
           "%cuBLAS");

    Best best{n, nullptr, 0, 0};
    for (const auto* c : configs) {
      CUDA_CHECK(cudaMemset(dC, 0xFF, hC.size() * sizeof(float)));  // NaN
      c->launch(M, N, K, dA, dB, dC);

      // A configuration that asks for more registers or shared memory than
      // the SM has fails to launch. That error doesn't break the context, so
      // report it and move on to the next config.
      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) {
        printf("  %-26s LAUNCH FAILED: %s\n", c->name, cudaGetErrorString(err));
        continue;
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
      CheckResult r = check(hC, hRef, K);

      float ms = 0;
      double gf = 0, pct = 0;
      if (r.ok) {
        ms = time_ms([&] { c->launch(M, N, K, dA, dB, dC); });
        gf = gflops(M, N, K, ms);
        pct = 100.0 * cublas_ms / ms;
        printf("  %-26s %-6s %10.3f %10.1f %8.1f%%\n", c->name, "ok", ms, gf, pct);
        if (gf > best.gflops) best = {n, c, gf, pct};
      } else {
        long row = r.first_bad / N, col = r.first_bad % N;
        printf("  %-26s FAIL   %ld wrong; first at C[%ld][%ld]: got %g, expected %g\n",
               c->name, r.num_bad, row, col, hC[r.first_bad], hRef[r.first_bad]);
      }
      if (csv)
        fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%f,%f,%f\n", prop.name,
                c->name, c->BM, c->BN, c->BK, c->TM, c->TN, c->WM, c->WN,
                c->threads, n, r.ok ? 1 : 0, ms, gf, pct);
    }
    if (best.cfg)
      printf("  best: %s, %.1f GFLOP/s (%.1f%% of cuBLAS)\n\n", best.cfg->name,
             best.gflops, best.pct);
    else
      printf("  no config passed\n\n");
    bests.push_back(best);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
  }

  printf("Best configuration per size\n");
  printf("%6s  %-26s %10s %9s\n", "size", "config", "GFLOP/s", "%cuBLAS");
  for (const auto& b : bests) {
    if (b.cfg)
      printf("%6d  %-26s %10.1f %8.1f%%\n", b.size, b.cfg->name, b.gflops, b.pct);
    else
      printf("%6d  %-26s\n", b.size, "(none passed)");
  }

  if (csv) fclose(csv);
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
