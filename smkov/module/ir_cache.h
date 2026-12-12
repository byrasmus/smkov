// Thread-safe bounded LRU cache for in-process compiled IR modules (smkov/jit.h).

#ifndef SMKOV_RUNTIME_IR_CACHE_H
#define SMKOV_RUNTIME_IR_CACHE_H

#include <smkov/jit/jit.h>
#include <smkov/module/compiled_module_cache.h>

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace smkov {
namespace runtime {

// Bounded LRU cache of compiled in-process IR modules keyed by canonical
// expression/input/stage key. Evicted modules remain safely callable while any
// external owner holds its std::shared_ptr<Module>.
template <class Module>
class ModuleLru {
 public:
  static constexpr std::size_t kDefaultCapacity = 256u;

  explicit ModuleLru(std::size_t capacity = kDefaultCapacity,
                     double max_bytes = std::numeric_limits<double>::infinity())
      : cache_(capacity, max_bytes) {}

  std::shared_ptr<Module> get(const std::string& key) {
    return cache_.get(key);
  }

  void put(const std::string& key, std::shared_ptr<Module> mod, double bytes = 0.0) {
    if (!mod || !mod->ok()) {
      return;
    }
    cache_.put(key, std::move(mod), bytes);
  }

  template <class BuildFn>
  std::shared_ptr<Module> get_or_compile(const std::string& key, BuildFn&& build_fn) {
    return cache_.get_or_compile(
        key, std::forward<BuildFn>(build_fn),
        [](const std::shared_ptr<Module>& mod) { return mod && mod->ok(); },
        [](const std::shared_ptr<Module>& mod) {
          return mod ? static_cast<double>(mod->code_bytes()) : 0.0;
        });
  }

  void clear() {
    cache_.clear();
  }

  std::size_t size() const {
    return cache_.size();
  }

 private:
  BoundedLruCache<Module> cache_;
};

using IrJitCache = ModuleLru<smkov::jit::CompiledIr>;
// Modules with several outputs: the rows that several functions of a solve share.
using IrMultiJitCache = ModuleLru<smkov::jit::CompiledMultiIr>;

inline IrJitCache& global_ir_jit_cache() {
  static IrJitCache cache;
  return cache;
}

inline IrMultiJitCache& global_ir_multi_jit_cache() {
  static IrMultiJitCache cache;
  return cache;
}

inline std::string ir_compile_cache_key(const ir::Graph& graph, const std::vector<int>& outs,
                                        const std::vector<std::string>& data_names,
                                        const std::vector<std::string>& param_names,
                                        bool allow_jit) {
  std::string key = ir::key_text(graph, outs);
  for (const auto* names : {&data_names, &param_names}) {
    key += "|";
    // A column name may hold any character, so each name carries its length.
    for (const auto& name : *names) {
      key += std::to_string(name.size()) + ":" + name;
    }
  }
  key += allow_jit ? "|1" : "|0";
  return key;
}

inline std::string ir_compile_cache_key(const ir::Graph& graph, int out,
                                        const std::vector<std::string>& data_names,
                                        const std::vector<std::string>& param_names,
                                        bool allow_jit) {
  return ir_compile_cache_key(graph, std::vector<int>{out}, data_names, param_names, allow_jit);
}

// Look up `cache_key` in the process-wide LRU cache (when non-empty), or
// compile via smkov::jit::compile() with per-key single-flight deduplication.
inline std::shared_ptr<smkov::jit::CompiledIr> compile_ir_cached(
    const smkov::ir::Graph& g, int out, const std::vector<std::string>& data_names,
    const std::vector<std::string>& param_names, bool allow_jit,
    const smkov::jit::StageConfig& stage, const std::string& cache_key) {
  auto build = [&] {
    return smkov::jit::compile(g, out, data_names, param_names, allow_jit, stage);
  };
  if (cache_key.empty()) {
    return build();
  }
  return global_ir_jit_cache().get_or_compile(cache_key, build);
}

}  // namespace runtime
}  // namespace smkov

#endif  // SMKOV_RUNTIME_IR_CACHE_H
