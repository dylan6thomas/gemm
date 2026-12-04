#pragma once

// Shared pieces of the test harness (gemm) and the tuner (gemm_autotune):
// random inputs, the cuBLAS reference, timing and the correctness check.
// Both programs measure the same way, so their numbers are comparable.

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common.cuh"

// "17,100,1024" -> {17, 100, 1024}
inline std::vector<int> parse_sizes(const std::string& s) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    if (comma == std::string::npos) comma = s.size();
    out.push_back(std::stoi(s.substr(pos, comma - pos)));
    pos = comma + 1;
  }
  return out;
}

inline void fill_random(std::vector<float>& v, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& x : v) x = dist(rng);
}

// cuBLAS is column-major. A row-major matrix is the same memory as its
// transpose in column-major, so row-major C = A*B is column-major
// C^T = B^T * A^T: pass B first, A second, and swap M and N.
inline void cublas_sgemm(cublasHandle_t h, int M, int N, int K,
                         const float* A, const float* B, float* C) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N,
                           A, K, &beta, C, N));
}

// Average milliseconds per call of run(). One warmup call, one call to
// estimate the cost, then enough repetitions to fill about 200 ms.
template <typename F>
float time_ms(F run) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  run();
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventRecord(start));
  run();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float est = 0;
  CUDA_CHECK(cudaEventElapsedTime(&est, start, stop));
  int reps = std::clamp(static_cast<int>(200.0f / std::max(est, 1e-3f)), 3,
                        1000);

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < reps; ++i) run();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());
  float total = 0;
  CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return total / reps;
}

struct CheckResult {
  bool ok = true;
  float max_err = 0;
  long num_bad = 0;
  long first_bad = -1;
};

// Different summation orders give slightly different FP32 results, and the
// rounding error grows roughly with sqrt(K). Indexing bugs give errors around
// 0.1-1 or NaN, far above this tolerance.
inline CheckResult check(const std::vector<float>& got,
                         const std::vector<float>& want, int K) {
  const float tol = 1e-4f * std::sqrt(static_cast<float>(K));
  CheckResult r;
  for (size_t i = 0; i < got.size(); ++i) {
    float err = std::fabs(got[i] - want[i]);
    if (!(err <= tol)) {  // written this way so NaN counts as a failure
      r.ok = false;
      if (r.first_bad < 0) r.first_bad = static_cast<long>(i);
      ++r.num_bad;
    }
    r.max_err = std::isnan(err) ? INFINITY : std::max(r.max_err, err);
  }
  return r;
}

inline double gflops(int M, int N, int K, float ms) {
  return 2.0 * M * N * K / (ms * 1e6);
}
