#pragma once

#include "common.cuh"

// To add a step: include its file here and add one line to kKernels below.
#include "kernels/01_naive.cuh"
#include "kernels/02_coalesced.cuh"
#include "kernels/03_shared.cuh"
#include "kernels/04_1d_blocktile.cuh"
#include "kernels/05_2d_blocktile.cuh"
#include "kernels/06_vectorized.cuh"
#include "kernels/07_double_buffer.cuh"
#include "kernels/08_warptile.cuh"
#include "kernels/09_autotune.cuh"
#include "kernels/09_dispatch.cuh"

struct KernelEntry {
  const char* name;
  GemmLaunchFn launch;
};

inline const KernelEntry kKernels[] = {
    {"01_naive", naive::launch},
    {"02_coalesced", coalesced::launch},
    {"03_shared", shared::launch},
    {"04_1d_blocktile", blocktile_1d::launch},
    {"05_2d_blocktile", blocktile_2d::launch},
    {"06_vectorized", vectorized::launch},
    {"07_double_buffer", double_buffer::launch},
    {"08_warptile", warptile::launch},
    {"09_autotune_128", autotune::launch<128, 128, 8, 8, 8, 32, 64>},
    {"09_autotuned", autotune::launch_best},
};
