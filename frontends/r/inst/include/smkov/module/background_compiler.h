// Language-agnostic non-blocking background compiler for model structure kernels.
//
// Compiles fused C++ kernels on a single low-priority worker thread so prepare
// and first-solve calls return immediately while the compiler builds and caches
// the shared library on disk. Subsequent solves pick up the compiled kernel as
// soon as it finishes. No language runtime API is called from the worker thread.

#ifndef SMKOV_MODULE_BACKGROUND_COMPILER_H
#define SMKOV_MODULE_BACKGROUND_COMPILER_H

#include <smkov/module/module_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

namespace smkov {
namespace runtime {

enum class BgCompileState { kMissing = 0, kCompiling = 1, kReady = 2, kFailed = 3 };

inline const char* bg_compile_state_name(BgCompileState state) noexcept {
  switch (state) {
    case BgCompileState::kMissing:
      return "missing";
    case BgCompileState::kCompiling:
      return "compiling";
    case BgCompileState::kReady:
      return "ready";
    case BgCompileState::kFailed:
    default:
      return "failed";
  }
}

struct BgCompileResult {
  BgCompileState state = BgCompileState::kMissing;
  ModuleStatus status = ModuleStatus::kOk;
  std::string key;
  std::string structure;
  std::string dll_path;
  std::vector<std::string> log;
};

struct BgCompileJob {
  std::string key;
  std::string structure;
  std::string source;
  std::string flags;
  ModuleBuildConfig cfg;
  std::string cxx_bin;
  std::vector<std::string> cxx_prefix_args;  // flags before src_path (std, opt, -I, ldflags)
  std::string path_prefix;                   // optional bin directory prepended to PATH (Windows)
  int timeout_seconds = 600;
};

namespace detail {

inline std::vector<std::string> split_log_lines(const std::string& raw) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    const std::size_t nl = raw.find('\n', pos);
    std::string line = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    lines.push_back(std::move(line));
    if (nl == std::string::npos) {
      break;
    }
    pos = nl + 1;
  }
  return lines;
}

#if defined(_WIN32)

inline std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) {
    return {};
  }
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) {
    return {};
  }
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

inline std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
    return arg;
  }
  std::wstring out;
  out.push_back(L'"');
  std::size_t bs = 0;
  for (wchar_t ch : arg) {
    if (ch == L'\\') {
      ++bs;
    } else if (ch == L'"') {
      out.append(bs * 2 + 1, L'\\');
      out.push_back(L'"');
      bs = 0;
    } else {
      if (bs > 0) {
        out.append(bs, L'\\');
        bs = 0;
      }
      out.push_back(ch);
    }
  }
  if (bs > 0) {
    out.append(bs * 2, L'\\');
  }
  out.push_back(L'"');
  return out;
}

inline std::vector<wchar_t> make_win_env_block(const std::string& path_prefix) {
  if (path_prefix.empty()) {
    return {};
  }
  const std::wstring prefix_w = utf8_to_wide(path_prefix);
  LPWCH env_raw = GetEnvironmentStringsW();
  if (!env_raw) {
    return {};
  }
  std::vector<wchar_t> block;
  const wchar_t* cur = env_raw;
  bool found_path = false;
  while (*cur != L'\0') {
    const std::size_t len = wcslen(cur);
    std::wstring entry(cur, len);
    if (!found_path && len >= 5 && (entry[0] == L'P' || entry[0] == L'p') &&
        (entry[1] == L'A' || entry[1] == L'a') && (entry[2] == L'T' || entry[2] == L't') &&
        (entry[3] == L'H' || entry[3] == L'h') && entry[4] == L'=') {
      found_path = true;
      std::wstring val = entry.substr(5);
      // Compare whole entries: the prefix may be part of another directory's path.
      if ((L";" + val + L";").find(L";" + prefix_w + L";") == std::wstring::npos) {
        entry = entry.substr(0, 5) + prefix_w + L";" + val;
      }
    }
    block.insert(block.end(), entry.begin(), entry.end());
    block.push_back(L'\0');
    cur += len + 1;
  }
  FreeEnvironmentStringsW(env_raw);
  if (!found_path) {
    std::wstring entry = L"PATH=" + prefix_w;
    block.insert(block.end(), entry.begin(), entry.end());
    block.push_back(L'\0');
  }
  block.push_back(L'\0');
  return block;
}

inline CompileInvocationResult run_compiler_process(const std::string& bin,
                                                    const std::vector<std::string>& args,
                                                    const std::string& path_prefix,
                                                    int timeout_seconds,
                                                    const std::atomic<bool>& stop_flag) {
  CompileInvocationResult out;
  if (bin.empty()) {
    out.log = {"No C++ compiler binary configured."};
    return out;
  }
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE h_read = nullptr;
  HANDLE h_write = nullptr;
  if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
    out.log = {"Failed to create pipe for background compiler."};
    return out;
  }
  SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

  std::wstring cmdline = quote_win_arg(utf8_to_wide(bin));
  for (const std::string& a : args) {
    cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(a));
  }
  std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
  cmd_buf.push_back(L'\0');
  std::vector<wchar_t> env_block = make_win_env_block(path_prefix);

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = h_write;
  si.hStdError = h_write;
  si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

  PROCESS_INFORMATION pi{};
  const DWORD flags = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS |
                      (env_block.empty() ? 0u : CREATE_UNICODE_ENVIRONMENT);
  const BOOL ok_proc =
      CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, flags,
                     env_block.empty() ? nullptr : env_block.data(), nullptr, &si, &pi);
  CloseHandle(h_write);
  if (!ok_proc) {
    CloseHandle(h_read);
    out.log = {"Failed to launch background C++ compiler: " + bin};
    return out;
  }

  std::string captured;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
  bool timed_out = false;
  char buf[4096];
  const auto expired = [&] {
    return stop_flag.load(std::memory_order_relaxed) ||
           std::chrono::steady_clock::now() >= deadline;
  };
  while (true) {
    DWORD avail = 0;
    // A compiler that keeps writing must not outlive the deadline.
    if (!expired() && PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
      DWORD got = 0;
      if (ReadFile(h_read, buf, sizeof(buf), &got, nullptr) && got > 0) {
        if (captured.size() < 262144u) {
          captured.append(buf, got);
        }
      }
      continue;
    }
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 25);
    if (wait_rc == WAIT_OBJECT_0) {
      // Drain any remaining pipe output.
      while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
        DWORD got = 0;
        if (!ReadFile(h_read, buf, sizeof(buf), &got, nullptr) || got == 0) {
          break;
        }
        if (captured.size() < 262144u) {
          captured.append(buf, got);
        }
      }
      break;
    }
    if (expired()) {
      timed_out = true;
      TerminateProcess(pi.hProcess, 1);
      WaitForSingleObject(pi.hProcess, 2000);
      break;
    }
  }
  DWORD exit_code = 1;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(h_read);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  out.log = split_log_lines(captured);
  if (timed_out) {
    out.log.push_back("Background compiler timed out or stopped during shutdown.");
    out.ok = false;
    return out;
  }
  out.ok = (exit_code == 0);
  return out;
}

#else

inline CompileInvocationResult run_compiler_process(const std::string& bin,
                                                    const std::vector<std::string>& args,
                                                    const std::string&, int timeout_seconds,
                                                    const std::atomic<bool>& stop_flag) {
  CompileInvocationResult out;
  if (bin.empty()) {
    out.log = {"No C++ compiler binary configured."};
    return out;
  }
  int pipefd[2] = {-1, -1};
  if (pipe(pipefd) != 0) {
    out.log = {"Failed to create pipe for background compiler."};
    return out;
  }
  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    out.log = {"Failed to initialize spawn file actions for background compiler."};
    return out;
  }
  const bool actions_ok =
      posix_spawn_file_actions_addclose(&actions, pipefd[0]) == 0 &&
      posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO) == 0 &&
      posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO) == 0 &&
      posix_spawn_file_actions_addclose(&actions, pipefd[1]) == 0;
  if (!actions_ok) {
    posix_spawn_file_actions_destroy(&actions);
    close(pipefd[0]);
    close(pipefd[1]);
    out.log = {"Failed to configure spawn file actions for background compiler."};
    return out;
  }
  std::vector<char*> argv;
  argv.reserve(args.size() + 2);
  argv.push_back(const_cast<char*>(bin.c_str()));
  for (const std::string& a : args) {
    argv.push_back(const_cast<char*>(a.c_str()));
  }
  argv.push_back(nullptr);
  pid_t pid = -1;
  const int spawn_rc = posix_spawnp(&pid, bin.c_str(), &actions, nullptr, argv.data(), ::environ);
  posix_spawn_file_actions_destroy(&actions);
  close(pipefd[1]);
  if (spawn_rc != 0 || pid <= 0) {
    close(pipefd[0]);
    out.log = {"Failed to spawn background C++ compiler."};
    return out;
  }
  if (setpriority(PRIO_PROCESS, static_cast<id_t>(pid), 10) != 0) {
    // Best-effort lower priority; ignore if disallowed.
  }
  const int fl = fcntl(pipefd[0], F_GETFL, 0);
  if (fl >= 0) {
    fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);
  }
  std::string captured;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
  int status = 0;
  bool finished = false;
  bool timed_out = false;
  char buf[4096];
  const auto expired = [&] {
    return stop_flag.load(std::memory_order_relaxed) ||
           std::chrono::steady_clock::now() >= deadline;
  };
  while (true) {
    ssize_t n = 0;
    // A compiler that keeps writing must not outlive the deadline.
    while (!expired() && (n = read(pipefd[0], buf, sizeof(buf))) > 0) {
      if (captured.size() < 262144u) {
        captured.append(buf, static_cast<std::size_t>(n));
      }
    }
    const pid_t w = waitpid(pid, &status, WNOHANG);
    if (w == pid) {
      finished = true;
      while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        if (captured.size() < 262144u) {
          captured.append(buf, static_cast<std::size_t>(n));
        }
      }
      break;
    }
    if (expired()) {
      timed_out = true;
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  close(pipefd[0]);
  out.log = split_log_lines(captured);
  if (timed_out || !finished) {
    out.log.push_back("Background compiler timed out or stopped during shutdown.");
    out.ok = false;
    return out;
  }
  out.ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
  return out;
}

#endif

}  // namespace detail

class BackgroundKernelCompiler {
 public:
  static constexpr std::size_t kMaxTracked = 1024u;

  BackgroundKernelCompiler() = default;

  ~BackgroundKernelCompiler() {
    shutdown();
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_.store(true, std::memory_order_relaxed);
      // Nothing compiles the queued jobs any more, so nobody should wait for them.
      for (const auto& job : queue_) {
        auto& result = results_[job.key];
        result.state = BgCompileState::kFailed;
        result.status = ModuleStatus::kCompileError;
        result.log = {"The background compiler was stopped."};
      }
      queue_.clear();
      cv_.notify_all();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  BgCompileResult poll(const std::string& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = results_.find(key);
    if (it == results_.end()) {
      BgCompileResult r;
      r.key = key;
      r.state = BgCompileState::kMissing;
      return r;
    }
    return it->second;
  }

  // Enqueue a compilation job if not already compiling, ready, or failed.
  // Returns the current state immediately without blocking.
  BgCompileResult submit(BgCompileJob job) {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_.load(std::memory_order_relaxed)) {
      BgCompileResult r;
      r.key = job.key;
      r.state = BgCompileState::kFailed;
      r.status = ModuleStatus::kCompileError;
      return r;
    }
    auto it = results_.find(job.key);
    if (it != results_.end()) {
      return it->second;
    }
    BgCompileResult pending;
    pending.state = BgCompileState::kCompiling;
    pending.key = job.key;
    pending.structure = job.structure;
    remember_locked(pending);
    queue_.push_back(std::move(job));
    if (!worker_.joinable()) {
      worker_ = std::thread(&BackgroundKernelCompiler::worker_loop, this);
    }
    cv_.notify_one();
    return pending;
  }

  // Wait until all queued/running jobs finish (or a specific key when non-empty),
  // up to `timeout_ms` (< 0 for no timeout). Returns true if no matching job is
  // still compiling.
  bool wait(const std::string& key = {}, int timeout_ms = -1) {
    std::unique_lock<std::mutex> lock(mu_);
    auto done = [&]() {
      if (!key.empty()) {
        auto it = results_.find(key);
        return it == results_.end() || it->second.state != BgCompileState::kCompiling;
      }
      for (const auto& kv : results_) {
        if (kv.second.state == BgCompileState::kCompiling) {
          return false;
        }
      }
      return queue_.empty();
    };
    if (timeout_ms < 0) {
      cv_done_.wait(lock, done);
      return true;
    }
    return cv_done_.wait_for(lock, std::chrono::milliseconds(timeout_ms), done);
  }

  std::vector<BgCompileResult> list() {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<BgCompileResult> out;
    out.reserve(order_.size());
    for (const std::string& k : order_) {
      auto it = results_.find(k);
      if (it != results_.end()) {
        out.push_back(it->second);
      }
    }
    return out;
  }

  // Drop cached status for a key (e.g. after cache eviction or in tests).
  void forget(const std::string& key) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = results_.find(key);
    if (it != results_.end() && it->second.state != BgCompileState::kCompiling) {
      results_.erase(it);
      order_.erase(std::remove(order_.begin(), order_.end(), key), order_.end());
    }
  }

 private:
  void remember_locked(const BgCompileResult& res) {
    auto it = results_.find(res.key);
    if (it == results_.end()) {
      order_.push_back(res.key);
    }
    results_[res.key] = res;
    while (order_.size() > kMaxTracked) {
      bool dropped = false;
      for (auto oit = order_.begin(); oit != order_.end(); ++oit) {
        auto rit = results_.find(*oit);
        if (rit == results_.end() || rit->second.state != BgCompileState::kCompiling) {
          if (rit != results_.end()) {
            results_.erase(rit);
          }
          order_.erase(oit);
          dropped = true;
          break;
        }
      }
      if (!dropped) {
        break;
      }
    }
  }

  void worker_loop() {
    while (true) {
      BgCompileJob job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&]() { return stop_.load(std::memory_order_relaxed) || !queue_.empty(); });
        if (stop_.load(std::memory_order_relaxed)) {
          break;
        }
        job = std::move(queue_.front());
        queue_.pop_front();
      }
      BgCompileResult res;
      res.key = job.key;
      res.structure = job.structure;
      try {
        const auto compile_fn = [&](const std::filesystem::path& src_path,
                                    const std::filesystem::path& built_path,
                                    const std::string&) -> CompileInvocationResult {
          std::vector<std::string> args = job.cxx_prefix_args;
          args.push_back(src_path.generic_u8string());
          args.push_back("-o");
          args.push_back(built_path.generic_u8string());
          return detail::run_compiler_process(job.cxx_bin, args, job.path_prefix,
                                              job.timeout_seconds, stop_);
        };
        const auto never_protected = [](const std::filesystem::path&) { return false; };
        const ModuleArtifactResult art =
            build_module_artifact(job.source, job.flags, job.cfg, compile_fn, never_protected);
        res.status = art.status;
        res.log = art.log;
        if (art.ok) {
          res.state = BgCompileState::kReady;
          res.dll_path = art.module_path.generic_u8string();
        } else {
          res.state = BgCompileState::kFailed;
        }
      } catch (const std::exception& e) {
        res.state = BgCompileState::kFailed;
        res.status = ModuleStatus::kCompileError;
        res.log = {e.what()};
      } catch (...) {
        res.state = BgCompileState::kFailed;
        res.status = ModuleStatus::kCompileError;
        res.log = {"Unknown error in background kernel compiler."};
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        remember_locked(res);
      }
      cv_done_.notify_all();
    }
    cv_done_.notify_all();
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable cv_done_;
  std::atomic<bool> stop_{false};
  std::deque<BgCompileJob> queue_;
  std::unordered_map<std::string, BgCompileResult> results_;
  std::deque<std::string> order_;
  std::thread worker_;
};

inline BackgroundKernelCompiler& global_background_compiler() {
  static BackgroundKernelCompiler* instance = []() {
    auto* ptr = new BackgroundKernelCompiler();
    std::atexit([]() {
      // Stop any in-flight compiler child processes cleanly at exit.
      global_background_compiler().shutdown();
    });
    return ptr;
  }();
  return *instance;
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_MODULE_BACKGROUND_COMPILER_H
