// smkov GPU runner: hardware-adaptive execution, program caching, VRAM
// chunking, and transparent CPU fallback.
//
// Executes any whole-horizon smkov::Solver via the optimal backend for the
// current host and GPU hardware:
//   * queries available OpenCL devices (zero build-time GPU SDK);
//   * chooses CPU vs GPU 1D (coalesced SoA) vs GPU 2D Cooperative (shared
//     memory duration reduction) using planner.h + driver kernel info;
//   * caches OpenCL contexts, command queues, and compiled binaries;
//   * chunks large portfolios automatically to fit within VRAM ceilings;
//   * falls back cleanly to smkov::solve_whole() on any GPU/driver error.

#ifndef SMKOV_GPU_RUNNER_H
#define SMKOV_GPU_RUNNER_H

#include <smkov/gpu/device_probe.h>
#include <smkov/gpu/runner.h>

#endif  // SMKOV_GPU_RUNNER_H
