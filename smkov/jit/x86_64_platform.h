// Platform setup and native JIT availability.

#ifndef SMKOV_JIT_DETAIL_X86_64_PLATFORM_H
#define SMKOV_JIT_DETAIL_X86_64_PLATFORM_H

#include <smkov/cpu/plugin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <smkov/jit/eval.h>
#include <smkov/jit/program.h>

#if defined(__x86_64__) && defined(SM_JIT_AVX2_ATTR) && !defined(SMKOV_NO_DISPATCH)
#define SMKOV_HAVE_X86_64_JIT 1
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#else
#define SMKOV_HAVE_X86_64_JIT 0
#endif

#endif  // SMKOV_JIT_DETAIL_X86_64_PLATFORM_H
