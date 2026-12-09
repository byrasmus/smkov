// smkov GPU umbrella header (optional, zero build-time GPU SDK).
//
// Include this header alongside <smkov/solver.h> to discover OpenCL FP64
// GPUs across vendors (NVIDIA, AMD, Intel, Apple), choose the optimal
// CPU vs GPU execution plan for the current hardware and workload, and
// execute whole-horizon smkov::Solver batches with transparent CPU fallback.

#ifndef SMKOV_GPU_H
#define SMKOV_GPU_H

#include <smkov/ir/emit_opencl.h>
#include <smkov/gpu/kernel_gen.h>

#include <smkov/gpu/device.h>
#include <smkov/gpu/opencl_loader.h>
#include <smkov/gpu/planner.h>
#include <smkov/gpu/gpu_runner.h>

#endif  // SMKOV_GPU_H
