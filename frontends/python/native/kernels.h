// Lookup of the kernels that this process compiled or loaded from the cache on disk.

#ifndef SMKOV_PYTHON_KERNELS_H
#define SMKOV_PYTHON_KERNELS_H

#include <smkov/module/module_runtime.h>

#include <memory>
#include <string>

#include "python_support.h"

namespace smkov_python {

// The kernel for a model structure, or null. The owner keeps the library loaded.
std::shared_ptr<const smkov::runtime::LoadedFusedKernel> find_compiled_kernel(
    const std::string& structure);

}  // namespace smkov_python

#endif  // SMKOV_PYTHON_KERNELS_H
