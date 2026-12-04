// GEMM test + benchmark harness.
//
// For each size, it fills A and B with random values, computes a reference C
// with cuBLAS, runs each selected kernel, checks it against the reference,
// and (unless --no-bench) times it next to cuBLAS.
//
//   ./build/gemm                         all kernels, default sizes
//   ./build/gemm --kernel 01             kernels whose name starts with "01"
//   ./build/gemm --sizes 17,100,1024     custom sizes (square: M = N = K)
//   ./build/gemm --no-bench              correctness only
//   ./build/gemm --csv results/run.csv   also write results as CSV
//   ./build/gemm --profile ...           launch each kernel once, no checks
//                                        or cuBLAS (for ncu / nsys)

#include <cstring>
#include <string>
#include <vector>

#include "bench.cuh"
#include "kernels.cuh"

struct Options {
  std::string kernel = "all";
  // Odd sizes catch bounds bugs; powers of two are the usual benchmark sizes.
  std::vector<int> sizes = {1, 17, 100, 255, 1000, 1024, 2048, 4096};
  std::string csv_path;
  bool bench = true;
  bool profile = false;
};

static void usage(const char* prog) {
  printf(
      "usage: %s [--kernel NAME|all] [--sizes N,N,...] [--no-bench]\n"
      "          [--csv FILE] [--profile]\n\nkernels:\n",
      prog);
  for (const auto& k : kKernels) printf("  %s\n", k.name);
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
    if (a == "--kernel") {
      opt.kernel = next();
    } else if (a == "--sizes") {
      opt.sizes = parse_sizes(next());
    } else if (a == "--no-bench") {
      opt.bench = false;
    } else if (a == "--csv") {
      opt.csv_path = next();
    } else if (a == "--profile") {
      opt.profile = true;
    } else {
      usage(argv[0]);
      exit(a == "--help" || a == "-h" ? 0 : 1);
    }
  }
  return opt;
}

static bool selected(const Options& opt, const char* name) {
  return opt.kernel == "all" ||
         std::strncmp(name, opt.kernel.c_str(), opt.kernel.size()) == 0;
}

int main(int argc, char** argv) {
  Options opt = parse_args(argc, argv);

  bool any = false;
  for (const auto& k : kKernels) any |= selected(opt, k.name);
  if (!any) {
    fprintf(stderr, "no kernel matches '%s'\n", opt.kernel.c_str());
    usage(argv[0]);
    return 1;
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  FILE* csv = nullptr;
  if (!opt.csv_path.empty()) {
    csv = fopen(opt.csv_path.c_str(), "w");
    if (!csv) {
      perror(opt.csv_path.c_str());
      return 1;
    }
    fprintf(csv, "gpu,kernel,M,N,K,correct,max_err,ms,gflops,pct_cublas\n");
  }

  if (!opt.profile) {
    printf("%6s  %-16s %-6s %10s %10s %10s %9s\n", "size", "kernel", "check",
           "max_err", "ms", "GFLOP/s", "%cuBLAS");
  }

  bool all_ok = true;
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

    if (opt.profile) {
      for (const auto& k : kKernels) {
        if (!selected(opt, k.name)) continue;
        printf("profiling %s at %d\n", k.name, n);
        k.launch(M, N, K, dA, dB, dC);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
      }
    } else {
      // Reference result.
      cublas_sgemm(handle, M, N, K, dA, dB, dRef);
      CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));

      float cublas_ms = 0;
      if (opt.bench) {
        cublas_ms =
            time_ms([&] { cublas_sgemm(handle, M, N, K, dA, dB, dRef); });
        printf("%6d  %-16s %-6s %10s %10.3f %10.1f %8.1f%%\n", n, "cublas",
               "-", "-", cublas_ms, gflops(M, N, K, cublas_ms), 100.0);
        if (csv)
          fprintf(csv, "%s,cublas,%d,%d,%d,1,0,%f,%f,100\n", prop.name, M, N,
                  K, cublas_ms, gflops(M, N, K, cublas_ms));
      }

      for (const auto& k : kKernels) {
        if (!selected(opt, k.name)) continue;

        // Fill C with NaN (all bits set), so any element the kernel never
        // writes shows up as a failure instead of happening to be right.
        CUDA_CHECK(cudaMemset(dC, 0xFF, hC.size() * sizeof(float)));
        k.launch(M, N, K, dA, dB, dC);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));

        CheckResult r = check(hC, hRef, K);
        all_ok &= r.ok;

        float ms = 0;
        if (opt.bench && r.ok) ms = time_ms([&] { k.launch(M, N, K, dA, dB, dC); });

        if (opt.bench && r.ok) {
          printf("%6d  %-16s %-6s %10.2e %10.3f %10.1f %8.1f%%\n", n, k.name,
                 "ok", r.max_err, ms, gflops(M, N, K, ms),
                 100.0 * cublas_ms / ms);
        } else {
          printf("%6d  %-16s %-6s %10.2e\n", n, k.name, r.ok ? "ok" : "FAIL",
                 r.max_err);
        }
        if (!r.ok) {
          long row = r.first_bad / N, col = r.first_bad % N;
          printf("        %ld of %ld elements wrong; first at C[%ld][%ld]: "
                 "got %g, expected %g\n",
                 r.num_bad, static_cast<long>(hC.size()), row, col,
                 hC[r.first_bad], hRef[r.first_bad]);
        }
        if (csv)
          fprintf(csv, "%s,%s,%d,%d,%d,%d,%g,%f,%f,%f\n", prop.name, k.name, M,
                  N, K, r.ok ? 1 : 0, r.max_err, ms,
                  ms > 0 ? gflops(M, N, K, ms) : 0.0,
                  ms > 0 ? 100.0 * cublas_ms / ms : 0.0);
      }
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
  }

  if (csv) fclose(csv);
  CUBLAS_CHECK(cublasDestroy(handle));
  return all_ok ? 0 : 1;
}
