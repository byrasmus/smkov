// smkov parallel execution primitives: OpenMP when available, portable C++17
// <thread> fallback otherwise (for builds without OpenMP such as CRAN macOS).
//
// Zero external dependencies and no language runtime headers. When _OPENMP is
// defined every helper compiles directly to OpenMP pragmas with zero extra
// indirection. When _OPENMP is not defined, work runs across std::thread
// workers (a lazy persistent pool on POSIX; scoped threads on Windows to avoid
// DLL-unload loader-lock hazards) while respecting OMP_NUM_THREADS and
// OMP_THREAD_LIMIT. A Windows module that is never unloaded can define
// SMKOV_USE_THREAD_POOL to get the persistent pool.

#ifndef SMKOV_PARALLEL_H
#define SMKOV_PARALLEL_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
#include <condition_variable>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#if defined(__APPLE__) && !defined(SMKOV_PTHREAD_WORKERS)
#define SMKOV_PTHREAD_WORKERS 1
#endif
#if defined(SMKOV_PTHREAD_WORKERS)
#include <pthread.h>

#include <memory>
#endif
#endif

namespace smkov {
namespace threading {

#ifdef _OPENMP
namespace detail {

// OpenMP requires a worker's exception to be caught inside its parallel block.
template <class F, class... Args>
inline void invoke_worker(std::exception_ptr& failure, F& fn, Args... args) noexcept {
  try {
    fn(args...);
  } catch (...) {
#pragma omp critical(smkov_worker_exception)
    {
      if (!failure) {
        failure = std::current_exception();
      }
    }
  }
}

}  // namespace detail
#else
namespace detail {

inline int parse_env_positive(const char* name) {
  const char* s = std::getenv(name);
  if (s == nullptr || *s == '\0')
    return 0;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end == s || v < 1 || v > 4096)
    return 0;
  return static_cast<int>(v);
}

inline thread_local bool g_in_parallel = false;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
  __asm__ __volatile__("yield" ::: "memory");
#endif
}

#if !defined(_WIN32) || defined(SMKOV_USE_THREAD_POOL)
#if defined(SMKOV_PTHREAD_WORKERS)
// std::thread gives a macOS worker 512 KiB of stack. A fused kernel needs a few
// KiB when it is optimised, but its inlined frames overflow that in a debug
// build. These workers have the 8 MiB of the main thread.
class WorkerThread {
 public:
  explicit WorkerThread(std::function<void()> body) {
    auto task = std::make_unique<std::function<void()>>(std::move(body));
    pthread_attr_t attributes;
    int status = pthread_attr_init(&attributes);
    if (status == 0) {
      status = pthread_attr_setstacksize(&attributes, std::size_t{8} << 20);
      if (status == 0)
        status = pthread_create(&thread_, &attributes, &WorkerThread::start, task.get());
      pthread_attr_destroy(&attributes);
    }
    if (status != 0)
      throw std::system_error(status, std::generic_category());
    task.release();  // owned by the started thread
    joinable_ = true;
  }
  WorkerThread(WorkerThread&& other) noexcept
      : thread_(other.thread_), joinable_(std::exchange(other.joinable_, false)) {}
  WorkerThread(const WorkerThread&) = delete;
  WorkerThread& operator=(const WorkerThread&) = delete;

  bool joinable() const {
    return joinable_;
  }
  void join() {
    pthread_join(thread_, nullptr);
    joinable_ = false;
  }

 private:
  static void* start(void* argument) {
    const std::unique_ptr<std::function<void()>> task(
        static_cast<std::function<void()>*>(argument));
    (*task)();
    return nullptr;
  }

  pthread_t thread_{};
  bool joinable_ = false;
};
#else
using WorkerThread = std::thread;
#endif

class ThreadPool {
 public:
  ThreadPool() = default;
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      gen_atomic_.store(++gen_, std::memory_order_release);
    }
    cv_.notify_all();
    for (WorkerThread& t : workers_) {
      if (t.joinable())
        t.join();
    }
  }

  template <class F>
  void run(int team, F&& fn) {
    if (team <= 1 || g_in_parallel) {
      fn(0, 1);
      return;
    }
    std::lock_guard<std::mutex> call_lk(call_mu_);
    ensure(team - 1);
    const int avail = static_cast<int>(workers_.size()) + 1;
    const int nt = std::min(team, avail);
    if (nt <= 1) {
      fn(0, 1);
      return;
    }
    std::function<void(int, int)> task(std::ref(fn));
    std::exception_ptr err = nullptr;
    std::mutex err_mu;
    {
      std::lock_guard<std::mutex> lk(mu_);
      task_ = &task;
      err_ = &err;
      err_mu_ = &err_mu;
      active_ = nt;
      done_ = 0;
      done_atomic_.store(0, std::memory_order_relaxed);
      gen_atomic_.store(++gen_, std::memory_order_release);
    }
    cv_.notify_all();
    g_in_parallel = true;
    try {
      task(0, nt);
    } catch (...) {
      std::lock_guard<std::mutex> elk(err_mu);
      if (!err)
        err = std::current_exception();
    }
    g_in_parallel = false;
    // Brief adaptive spin before condvar wait cuts fork/join latency on POSIX/macOS.
    for (int spin = 0; spin < 512 && done_atomic_.load(std::memory_order_acquire) < nt - 1;
         ++spin) {
      cpu_relax();
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      done_cv_.wait(lk, [this, nt] { return done_ == nt - 1; });
      task_ = nullptr;
      err_ = nullptr;
      err_mu_ = nullptr;
      active_ = 0;
    }
    if (err)
      std::rethrow_exception(err);
  }

 private:
  void ensure(int need) {
    while (static_cast<int>(workers_.size()) < need) {
      const int tid = static_cast<int>(workers_.size()) + 1;
      try {
        workers_.emplace_back([this, tid] { worker_loop(tid); });
      } catch (const std::system_error&) {
        // Thread creation unavailable (e.g. resource limit or missing -pthread):
        // cap pool at the workers created so far and proceed cleanly.
        break;
      }
    }
  }

  void worker_loop(int tid) {
    uint64_t seen = 0;
    for (;;) {
      std::function<void(int, int)>* task = nullptr;
      std::exception_ptr* err = nullptr;
      std::mutex* err_mu = nullptr;
      int nt = 0;
      for (int spin = 0; spin < 512 && gen_atomic_.load(std::memory_order_acquire) == seen;
           ++spin) {
        cpu_relax();
      }
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this, seen] { return gen_ != seen; });
        seen = gen_;
        if (stop_)
          return;
        nt = active_;
        task = task_;
        err = err_;
        err_mu = err_mu_;
      }
      if (tid < nt && task != nullptr) {
        g_in_parallel = true;
        try {
          (*task)(tid, nt);
        } catch (...) {
          if (err_mu != nullptr && err != nullptr) {
            std::lock_guard<std::mutex> elk(*err_mu);
            if (!*err)
              *err = std::current_exception();
          }
        }
        g_in_parallel = false;
        std::lock_guard<std::mutex> lk(mu_);
        const int finished = ++done_;
        done_atomic_.store(finished, std::memory_order_release);
        if (finished == nt - 1)
          done_cv_.notify_one();
      }
    }
  }

  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::vector<WorkerThread> workers_;
  std::function<void(int, int)>* task_ = nullptr;
  std::exception_ptr* err_ = nullptr;
  std::mutex* err_mu_ = nullptr;
  std::atomic<uint64_t> gen_atomic_{0};
  std::atomic<int> done_atomic_{0};
  uint64_t gen_ = 0;
  int active_ = 0;
  int done_ = 0;
  bool stop_ = false;
};

inline ThreadPool& global_pool() {
#ifdef _WIN32
  // Windows ends the workers before it runs the destructors of a DLL, so joining them there
  // would wait forever. The process owns this pool until it exits.
  static ThreadPool* const pool = new ThreadPool;
  return *pool;
#else
  static ThreadPool pool;
  return pool;
#endif
}
#endif

}  // namespace detail
#endif  // !_OPENMP

inline int num_procs() {
#ifdef _OPENMP
  return omp_get_num_procs();
#else
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0u ? static_cast<int>(hw) : 1;
#endif
}

inline int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  int n = num_procs();
  const int env_num = detail::parse_env_positive("OMP_NUM_THREADS");
  if (env_num > 0)
    n = env_num;
  const int env_lim = detail::parse_env_positive("OMP_THREAD_LIMIT");
  if (env_lim > 0 && env_lim < n)
    n = env_lim;
  return std::max(1, n);
#endif
}

// Below this many doubles (1 MiB) a copy or scan stays on the calling thread:
// starting a team costs more than it saves on data that fits in cache. Above
// it, a team also takes the first-touch page faults of fresh output memory in
// parallel, which dominate the cost of filling a newly allocated vector.
constexpr std::size_t kParallelMinValues = std::size_t{1} << 17;

// The steps of a cheap recursion that are worth one more worker. OpenMP keeps its workers spinning
// between regions. The standard library's workers sleep, and waking them costs about 0.1 ms.
#ifdef _OPENMP
constexpr int kMinStepsPerWorker = 256;
#else
constexpr int kMinStepsPerWorker = 16384;
#endif

// Team size for a memory-bound pass over n doubles.
inline int memory_team(int threads, std::size_t n) {
  return n < kParallelMinValues ? 1 : std::max(1, threads);
}

// Run fn(int tid, int nt) across up to `team` threads (tid = 0..nt-1).
template <class F>
inline void run_team(int team, F&& fn) {
  if (team <= 1) {
    fn(0, 1);
    return;
  }
#ifdef _OPENMP
  std::exception_ptr failure;
#pragma omp parallel num_threads(team)
  { detail::invoke_worker(failure, fn, omp_get_thread_num(), omp_get_num_threads()); }
  if (failure) {
    std::rethrow_exception(failure);
  }
#elif !defined(_WIN32) || defined(SMKOV_USE_THREAD_POOL)
  detail::global_pool().run(team, std::forward<F>(fn));
#else
  if (detail::g_in_parallel) {
    fn(0, 1);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(team - 1));
  std::exception_ptr err = nullptr;
  std::mutex err_mu;
  std::atomic<int> ready_nt{0};
  std::mutex start_mu;
  std::condition_variable start_cv;
  int spawned = 0;
  for (int t = 1; t < team; ++t) {
    try {
      workers.emplace_back([&, tid = t] {
        int nt = 0;
        {
          std::unique_lock<std::mutex> lk(start_mu);
          start_cv.wait(lk, [&] { return ready_nt.load(std::memory_order_acquire) > 0; });
          nt = ready_nt.load(std::memory_order_relaxed);
        }
        detail::g_in_parallel = true;
        try {
          fn(tid, nt);
        } catch (...) {
          std::lock_guard<std::mutex> elk(err_mu);
          if (!err)
            err = std::current_exception();
        }
        detail::g_in_parallel = false;
      });
      ++spawned;
    } catch (const std::system_error&) {
      break;
    }
  }
  const int nt = spawned + 1;
  {
    std::lock_guard<std::mutex> lk(start_mu);
    ready_nt.store(nt, std::memory_order_release);
  }
  start_cv.notify_all();
  detail::g_in_parallel = true;
  try {
    fn(0, nt);
  } catch (...) {
    std::lock_guard<std::mutex> elk(err_mu);
    if (!err)
      err = std::current_exception();
  }
  detail::g_in_parallel = false;
  for (std::thread& w : workers) {
    if (w.joinable())
      w.join();
  }
  if (err)
    std::rethrow_exception(err);
#endif
}

// Static contiguous partition of [0, count): calls fn(tid, beg, end).
template <class Index, class F>
inline void for_static(int team, Index count, F&& fn) {
  if (count <= 0)
    return;
  const auto extent = static_cast<std::uintmax_t>(count);
  const auto requested = static_cast<std::uintmax_t>(std::max(1, team));
  const int use = static_cast<int>(std::min(extent, requested));
  if (use <= 1) {
    fn(0, static_cast<Index>(0), count);
    return;
  }
  run_team(use, [extent, &fn](int tid, int nt) {
    const auto threads = static_cast<std::uintmax_t>(nt);
    const auto block = extent / threads;
    const auto remainder = extent % threads;
    // floor(extent * worker / threads) without overflowing the product.
    const auto boundary = [&](int i) {
      const auto worker = static_cast<std::uintmax_t>(i);
      return static_cast<Index>(block * worker + remainder * worker / threads);
    };
    const Index beg = boundary(tid);
    const Index end = boundary(tid + 1);
    if (end > beg)
      fn(tid, beg, end);
  });
}

// AddressSanitizer reports writes between the size and the capacity of a vector.
#if defined(__SANITIZE_ADDRESS__)
constexpr bool kTouchReservedMemory = false;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr bool kTouchReservedMemory = false;
#else
constexpr bool kTouchReservedMemory = true;
#endif
#else
constexpr bool kTouchReservedMemory = true;
#endif

// A vector of n copies of `value`. Threads touch pages in parallel first so OS
// page faults amortize across cores, and `resize(n, value)` fills in one pass.
inline std::vector<double> make_filled(std::size_t n, double value, int threads) {
  std::vector<double> values;
  values.reserve(n);
  const int team = kTouchReservedMemory ? memory_team(threads, n) : 1;
  if (team > 1) {
    constexpr std::size_t kPage = 4096 / sizeof(double);
    double* const memory = values.data();
    for_static(team, (n + kPage - 1) / kPage, [memory](int, std::size_t begin, std::size_t end) {
      for (std::size_t page = begin; page < end; ++page)
        ::new (static_cast<void*>(memory + page * kPage)) double(0.0);
    });
  }
  values.resize(n, value);
  return values;
}

// A vector of n zeros. The threads are the first to touch the pages of a large one, because the
// page faults of fresh memory cost more than writing the zeros.
inline std::vector<double> make_zeros(std::size_t n, int threads) {
  return make_filled(n, 0.0, threads);
}

// Contiguous zero-initialized double buffer that faults and zeroes pages in a
// single parallel pass (no serial resize() memset and no ASan container-overflow).
class ZeroedBuffer {
 public:
  ZeroedBuffer() = default;
  ZeroedBuffer(std::size_t n, int threads) {
    reset_zero(n, threads);
  }
  ZeroedBuffer(ZeroedBuffer&& other) noexcept
      : data_(std::move(other.data_)), size_(std::exchange(other.size_, 0)) {}
  ZeroedBuffer& operator=(ZeroedBuffer&& other) noexcept {
    if (this != &other) {
      data_ = std::move(other.data_);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }
  ZeroedBuffer(const ZeroedBuffer&) = delete;
  ZeroedBuffer& operator=(const ZeroedBuffer&) = delete;

  void reset_zero(std::size_t n, int threads) {
    if (n == 0) {
      data_.reset();
      size_ = 0;
      return;
    }
    std::unique_ptr<double[]> fresh(new double[n]);
    double* const ptr = fresh.get();
    const int team = memory_team(threads, n);
    if (team > 1) {
      for_static(team, n, [ptr](int, std::size_t beg, std::size_t end) {
        std::fill_n(ptr + beg, end - beg, 0.0);
      });
    } else {
      std::fill_n(ptr, n, 0.0);
    }
    data_ = std::move(fresh);
    size_ = n;
  }

  double* data() noexcept {
    return data_.get();
  }
  const double* data() const noexcept {
    return data_.get();
  }
  std::size_t size() const noexcept {
    return size_;
  }
  bool empty() const noexcept {
    return size_ == 0;
  }
  double* begin() noexcept {
    return data_.get();
  }
  double* end() noexcept {
    return data_.get() + size_;
  }
  const double* begin() const noexcept {
    return data_.get();
  }
  const double* end() const noexcept {
    return data_.get() + size_;
  }
  double& operator[](std::size_t i) noexcept {
    return data_[i];
  }
  const double& operator[](std::size_t i) const noexcept {
    return data_[i];
  }

 private:
  std::unique_ptr<double[]> data_;
  std::size_t size_ = 0;
};

// Dynamic chunked scheduling of [0, count): calls fn(tid, g) for each g.
template <class F>
inline void for_dynamic(int team, int count, int chunk, F&& fn) {
  if (count <= 0)
    return;
  if (chunk < 1)
    chunk = 1;
  const int use = std::max(1, std::min(team, count));
  if (use <= 1) {
    for (int g = 0; g < count; ++g)
      fn(0, g);
    return;
  }
#ifdef _OPENMP
  std::exception_ptr failure;
#pragma omp parallel num_threads(use)
  {
    const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, chunk)
    for (int g = 0; g < count; ++g)
      detail::invoke_worker(failure, fn, tid, g);
  }
  if (failure) {
    std::rethrow_exception(failure);
  }
#else
  // A worker can claim a chunk past count, and its end can be past INT_MAX.
  std::atomic<std::int64_t> next{0};
  run_team(use, [count, chunk, &next, &fn](int tid, int) {
    for (;;) {
      const std::int64_t g0 = next.fetch_add(chunk, std::memory_order_relaxed);
      if (g0 >= count)
        break;
      const int g1 = static_cast<int>(std::min<std::int64_t>(count, g0 + chunk));
      for (int g = static_cast<int>(g0); g < g1; ++g)
        fn(tid, g);
    }
  });
#endif
}

}  // namespace threading
}  // namespace smkov

#endif  // SMKOV_PARALLEL_H
