// smkov answer: the engine builds a batch's answers from the bound model.
//
// A batch (smkov/batch.h) asks for every intensity, payment and weight in
// an evaluation context. Each expression is a sum of products of factors of
// the bound model: a number, or a leaf the binding evaluates (a function of
// t, d and the individual's data). The engine walks every request itself:
// it finds the expression's terms, works out which axes a tabulated leaf
// varies over in the context, finds the table among those already made for
// the batch (or, when it is valid for every batch, for the solve), and asks
// the binding only for a table it does not have. A leaf the binding does not
// tabulate (a compiled function, a function evaluated at every step, one
// evaluated by its own rules) is asked for as a whole factor. The binding
// keeps the values alive; the answers point into them.
//
//   Graph g = ...;                     // once per bound model
//   Answers a(g);                      // once per solve
//   a.begin_batch(batch);
//   ExprSpec e = a.answer(root, context_index, dynamic, host);
//
// What is kept between batches is the tables valid for every batch of the
// solve (they depend on no individual); nothing is kept between solves. No
// language runtime is included.

#ifndef SMKOV_ANSWER_H
#define SMKOV_ANSWER_H

#include <smkov/base/error.h>
#include <smkov/cpu/solver.h>
#include <smkov/table/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <smkov/solve/batch.h>
#include <smkov/xgboost/leaf_cache.h>

namespace smkov {
namespace answer {

// An argument of a traced function: the time or duration coordinate of the
// context, a data column of the batch or a parameter (by index).
struct Arg {
  enum Kind { TIME = 0, DURATION = 1, DATA = 2, PARAM = 3 };
  int kind = TIME;
  int index = 0;
};

// A traced function's table program (smkov::table::IrTable): one row per
// node (operation, first and second operand), its literals and arguments;
// `duration` >= 0 when the table is over durations alone and its one
// argument is the duration: each distinct duration is computed once.
struct Program {
  std::vector<int> op;
  std::vector<int> x;
  std::vector<int> y;
  std::vector<double> literals;
  std::vector<Arg> args;
  int duration = -1;
};

// A factor node of the bound model.
struct Leaf {
  enum Kind { NUMBER = 0, TABLE = 1, OTHER = 2 };
  int kind = OTHER;
  double value = 0.0;  // NUMBER
  long uid = 0;        // TABLE: the leaf's identity (shared leaves have one)
  // TABLE: reads time, duration, the individual's data
  bool t = false;
  bool d = false;
  bool b = false;
  bool exp = false;  // TABLE: the table holds the log of the factor
  int program = -1;  // TABLE: its program in Graph::programs; -1: the binding makes the table
};

// The bound model: factor nodes, every expression root as its terms (each a
// list of factor node indices), and the table programs of traced leaves.
struct Graph {
  std::vector<Leaf> leaves;
  std::vector<std::vector<std::vector<int>>> roots;
  std::vector<Program> programs;
};

// A batch's inputs to the table programs: each data column (nullptr when it
// is not a plain double vector) and each parameter (param_ok false when it
// is not one double); `block` points between checks of a table against the
// binding's function; `engine` false: every table is the binding's (for its
// report and counters).
struct Inputs {
  static constexpr int kUnboundedProbeBlock = 1 << 30;
  std::vector<const double*> data;
  std::vector<std::size_t> data_len;
  std::vector<double> params;
  std::vector<char> param_ok;
  int block = 32768;
  bool engine = true;
  int threads = 1;
  detail::LeafTableCache* leaf_cache = nullptr;
};

// The binding's side.
struct Host {
  virtual ~Host() = default;
  // The values of TABLE leaf `leaf` in context `context` over the axes
  // `axes` (a subset of "b", "n", "k" in that order, the last fastest);
  // false when the leaf cannot be tabulated in this batch (then factor() is
  // asked). The values must stay alive as long as the batch's solver.
  virtual bool table(int leaf, int context, const std::vector<std::string>& axes, const double*& v,
                     std::size_t& len, bool global) = 0;
  // Any factor in context `context`, made by the binding's own rules.
  virtual FactorSpec factor(int leaf, int context, int dynamic) = 0;
  // Whether a traced leaf's table may be used in this batch (the bindings of
  // the names its trace calls); asked once per leaf and batch.
  virtual bool ready(int leaf) = 0;
  // Whether `out` (rows x cols, row by row) agrees with the leaf's function
  // at a few points of each block of `block_rows` rows, from the inputs `in`.
  virtual bool check(int leaf, const std::vector<table::IrInput>& in, const double* out,
                     std::size_t len, int rows, int cols, int block_rows) = 0;
  // The leaf's table disagrees with its function in context `context`: it is
  // evaluated by the binding's own rules (factor()), with that reason.
  virtual void reject(int leaf, int context) = 0;
};

class Answers {
 public:
  explicit Answers(const Graph& g) : g_(&g), numbers_(g.leaves.size()) {
    for (std::size_t i = 0; i < g.leaves.size(); ++i)
      numbers_[i] = g.leaves[i].value;
  }

  // `reuse` false: nothing is looked up again, every request is answered on
  // its own (the binding's check that reuse changes no number).
  void begin_batch(const batch::Batch& b, bool reuse = true, const Inputs* inputs = nullptr) {
    batch_ = &b;
    inputs_ = inputs;
    ready_.clear();
    reuse_ = reuse;
    ++batch_no_;
    batch_tables_.clear();
    batch_exp_tables_.clear();
    batch_owned_.clear();
    factors_.clear();
    exprs_.clear();
  }

  std::size_t solve_owned_count() const noexcept {
    return solve_owned_.size();
  }
  std::size_t batch_owned_count() const noexcept {
    return batch_owned_.size();
  }

  // The answer to expression `root` (-1: none) in batch context `context`.
  ExprSpec answer(int root, int context, int dynamic, Host& host) {
    ExprSpec out;
    if (root < 0)
      return out;
    if (root >= static_cast<int>(g_->roots.size()))
      fail("internal: unknown expression %d", root);
    const std::uint64_t key = pack_key(root, context);
    auto hit = reuse_ ? exprs_.find(key) : exprs_.end();
    if (hit != exprs_.end())
      return hit->second;
    for (const std::vector<int>& term : g_->roots[root]) {
      std::vector<FactorSpec> fs;
      fs.reserve(term.size());
      for (int leaf : term)
        fs.push_back(factor(leaf, context, dynamic, host));
      out.terms.push_back(std::move(fs));
    }
    if (reuse_)
      exprs_.emplace(key, out);
    return out;
  }

 private:
  struct TableDeleter {
    std::size_t length;

    void operator()(double* data) const noexcept {
      std::allocator<double>{}.deallocate(data, length);
    }
  };

  using OwnedTable = std::shared_ptr<double[]>;

  static OwnedTable allocate_table(std::size_t length) {
    const std::size_t size = std::max<std::size_t>(1, length);
    OwnedTable table(std::allocator<double>{}.allocate(size), TableDeleter{size});
    std::uninitialized_default_construct_n(table.get(), size);
    return table;
  }

  static std::uint64_t pack_key(int a, int b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
  }

  const Graph* g_;
  const batch::Batch* batch_ = nullptr;
  long batch_no_ = 0;  // which batch of the solve
  const Inputs* inputs_ = nullptr;
  std::unordered_map<int, bool> ready_;  // Host::ready() of each leaf in the batch
  bool reuse_ = true;
  std::vector<double> numbers_;  // one value per NUMBER leaf, at a fixed address
  // tables by value key: for the batch, and those valid for every batch
  std::unordered_map<std::string, std::pair<const double*, std::size_t>> batch_tables_,
      solve_tables_;
  // IR tables and exp() tables split by lifetime so batch_owned_ frees on begin_batch()
  // while solve_owned_ keeps global == true pointers valid across all batches.
  std::deque<OwnedTable> solve_owned_, batch_owned_;
  std::unordered_map<std::string, std::pair<const double*, std::size_t>> solve_exp_tables_,
      batch_exp_tables_;
  std::unordered_map<std::uint64_t, FactorSpec> factors_;
  std::unordered_map<std::uint64_t, ExprSpec> exprs_;

  FactorSpec factor(int leaf, int context, int dynamic, Host& host) {
    const std::uint64_t key = pack_key(leaf, context);
    auto hit = reuse_ ? factors_.find(key) : factors_.end();
    if (hit != factors_.end())
      return hit->second;
    if (leaf < 0 || leaf >= static_cast<int>(g_->leaves.size()))
      fail("internal: unknown factor %d", leaf);
    const Leaf& L = g_->leaves[leaf];
    FactorSpec out;
    if (L.kind == Leaf::NUMBER) {
      out.v = &numbers_[leaf];
      out.len = 1;
    } else if (L.kind == Leaf::TABLE && !tabulated(L, leaf, context, host, out)) {
      out = host.factor(leaf, context, dynamic);
    } else if (L.kind == Leaf::OTHER) {
      out = host.factor(leaf, context, dynamic);
    }
    if (reuse_)
      factors_.emplace(key, out);
    return out;
  }

  // As the R package's value_key(): the leaf, its axes and their sizes, and
  // the keys of the coordinates it reads; `global` when the values depend on
  // no individual (valid for every batch of the solve).
  bool tabulated(const Leaf& L, int leaf, int context, Host& host, FactorSpec& out) {
    const batch::Context& ctx = batch_->contexts()[context];
    if ((L.t && !ctx.t.present) || (L.d && !ctx.d.present))
      return false;
    bool has[3] = {L.b, false, false};
    const auto add = [&has](const batch::Coordinate& c) {
      for (const std::string& dim : c.dims)
        has[dim == "b" ? 0 : dim == "n" ? 1 : 2] = true;
    };
    if (L.t)
      add(ctx.t);
    if (L.d)
      add(ctx.d);
    // a leaf on all three axes is evaluated at every step (the binding's factor)
    if (has[0] && has[1] && has[2])
      return false;
    std::vector<std::string> axes;
    const char* names[3] = {"b", "n", "k"};
    const int sizes[3] = {ctx.nb, ctx.nn, ctx.nk};
    std::string key = "ir:" + std::to_string(L.uid) + "|";
    for (int a = 0; a < 3; ++a) {
      if (!has[a])
        continue;
      axes.push_back(names[a]);
      key += names[a];
    }
    key += "|";
    for (std::size_t i = 0; i < axes.size(); ++i) {
      if (i)
        key += "x";
      key += std::to_string(sizes[axes[i] == "b" ? 0 : axes[i] == "n" ? 1 : 2]);
    }
    bool global = !has[0];
    for (const batch::Coordinate* c : {L.t ? &ctx.t : nullptr, L.d ? &ctx.d : nullptr}) {
      if (c == nullptr)
        continue;
      if (c->key.empty()) {
        key += "|" + ctx.id;
        global = false;
        break;
      }
      key += "|" + c->key;
      global = global && c->invariant;
    }
    auto& store = global ? solve_tables_ : batch_tables_;
    auto hit = reuse_ ? store.find(key) : store.end();
    const double* v = nullptr;
    std::size_t len = 0;
    if (hit != store.end()) {
      v = hit->second.first;
      len = hit->second.second;
    } else {
      int made = -1;  // 1: computed here, 0: rejected, -1: the binding makes it
      if (L.program >= 0 && inputs_ != nullptr && inputs_->engine)
        made = run(L, leaf, context, ctx, has, global, host, v, len);
      if (made == 0)
        return false;
      if (made < 0 && !host.table(leaf, context, axes, v, len, global))
        return false;
      if (reuse_)
        store.emplace(key, std::make_pair(v, len));
    }
    if (L.exp) {
      auto& exp_store = global ? solve_exp_tables_ : batch_exp_tables_;
      auto& owned_store = global ? solve_owned_ : batch_owned_;
      auto e = reuse_ ? exp_store.find(key) : exp_store.end();
      if (e == exp_store.end()) {
        auto dst = allocate_table(len);
        const int th = inputs_ != nullptr ? inputs_->threads : 1;
        if (len > 0)
          table::vector_math(v, dst.get(), static_cast<std::ptrdiff_t>(len), table::MATH_EXP, th);
        const double* ptr = dst.get();
        owned_store.push_back(std::move(dst));
        e = exp_store.insert_or_assign(key, std::make_pair(ptr, len)).first;
      }
      v = e->second.first;
    }
    out.v = v;
    out.len = len;
    if (len > 1) {
      long stride = 1;
      long* st[3] = {&out.sb, &out.sn, &out.sk};
      for (int a = 2; a >= 0; --a) {
        if (!has[a])
          continue;
        *st[a] = stride;
        stride *= sizes[a];
      }
    }
    // A stride of zero along individuals means that no individual's value
    // differs (shared states, member-free tasks). The table of a batch of one
    // individual keeps a non-zero stride, so that test does not depend on the
    // batch size; b is 0, so its one value is still the one read. (A table of
    // several individuals with one value has rows the binding found equal.)
    if (has[0] && out.sb == 0 && sizes[0] == 1)
      out.sb = 1;
    return true;
  }

  // The table of traced leaf `leaf` over the axes `has`, computed here with
  // its program: 1 with v and len set, 0 when it disagrees with its function
  // (Host::reject()), -1 when the binding is to make it (an input it cannot
  // have here, or a missing value in the result).
  int run(const Leaf& L, int leaf, int context, const batch::Context& ctx, const bool (&has)[3],
          bool global, Host& host, const double*& v, std::size_t& len) {
    const Program& P = g_->programs[L.program];
    auto rd = ready_.find(leaf);
    if (rd == ready_.end())
      rd = ready_.emplace(leaf, host.ready(leaf)).first;
    if (!rd->second)
      return -1;
    const int sizes[3] = {ctx.nb, ctx.nn, ctx.nk};
    // the table's axes: one (one row) or two (slow rows, fast columns)
    int slow = -1;
    int fast = -1;
    for (int a = 0; a < 3; ++a) {
      if (!has[a])
        continue;
      slow = fast;
      fast = a;
    }
    const int rows = slow >= 0 ? sizes[slow] : 1;
    const int cols = fast >= 0 ? sizes[fast] : 1;
    std::vector<table::IrInput> in(P.args.size());
    for (std::size_t j = 0; j < P.args.size(); ++j) {
      const Arg& a = P.args[j];
      const double* p = nullptr;
      std::size_t n = 0;
      int over = -1;  // the axis the values vary over
      if (a.kind == Arg::TIME || a.kind == Arg::DURATION) {
        const batch::Coordinate& c = a.kind == Arg::TIME ? ctx.t : ctx.d;
        if (!c.present || c.dims.size() > 1)
          return -1;
        p = c.v.data();
        n = c.v.size();
        if (c.dims.size() == 1)
          over = c.dims[0] == "b" ? 0 : c.dims[0] == "n" ? 1 : 2;
      } else if (a.kind == Arg::DATA) {
        if (a.index < 0 || a.index >= static_cast<int>(inputs_->data.size()) ||
            inputs_->data[a.index] == nullptr) {
          return -1;
        }
        p = inputs_->data[a.index];
        n = inputs_->data_len[a.index];
        over = 0;
      } else {
        if (a.index < 0 || a.index >= static_cast<int>(inputs_->params.size()) ||
            !inputs_->param_ok[a.index]) {
          return -1;
        }
        p = &inputs_->params[a.index];
        n = 1;
      }
      int ax = table::IR_UNIFORM;
      if (n > 1 && over >= 0)
        ax = slow < 0 ? table::IR_GRID : over == fast ? table::IR_COLS : table::IR_ROWS;
      in[j] = table::IrInput{p, n, ax};
    }
    // a table over durations alone: each distinct duration once
    std::vector<double> distinct;
    std::vector<int> map;
    if (P.duration >= 0 && P.args.size() == 1 && slow < 0 && in[0].len > 1 &&
        duration_index(in[0].v, in[0].len, distinct, map)) {
      in[0] = table::IrInput{distinct.data(), distinct.size(), table::IR_GRID};
    }
    const int width = distinct.empty() ? cols : static_cast<int>(distinct.size());
    detail::LeafCacheKey cache_key;
    const bool use_cache =
        (inputs_->leaf_cache != nullptr && map.empty() &&
         detail::LeafTableCache::make_key(leaf, context, rows, width, in, cache_key));
    if (use_cache) {
      std::shared_ptr<double[]> hit;
      std::size_t hit_len = 0;
      if (inputs_->leaf_cache->find(cache_key, hit, hit_len)) {
        v = hit.get();
        len = hit_len;
        (global ? solve_owned_ : batch_owned_).push_back(std::move(hit));
        return 1;
      }
    }
    try {
      const table::IrTable program(P.op.data(), P.x.data(), P.y.data(),
                                   static_cast<int>(P.op.size()), P.literals.data(), in.data(),
                                   static_cast<int>(in.size()), rows, width);
      if (!program.inputs_ok())
        return -1;
      const std::size_t out_len = program.length();
      auto out = allocate_table(out_len);
      if (!program.run<false>(out.get(), nullptr, nullptr, inputs_->threads))
        return -1;
      const int block_rows = slow >= 0 ? std::max(1, inputs_->block / std::max(1, width)) : 1;
      if (!host.check(leaf, in, out.get(), out_len, rows, width, block_rows)) {
        host.reject(leaf, context);
        return 0;
      }
      std::size_t final_len = out_len;
      if (!map.empty() && out_len > 1) {
        final_len = map.size();
        auto full = allocate_table(final_len);
        for (std::size_t i = 0; i < final_len; ++i)
          full[i] = out[static_cast<std::size_t>(map[i])];
        out.swap(full);
      }
      if (use_cache) {
        inputs_->leaf_cache->put(cache_key, out, final_len);
      }
      v = out.get();
      len = final_len;
      (global ? solve_owned_ : batch_owned_).push_back(std::move(out));
      return 1;
    } catch (const error&) {
      host.reject(leaf, context);
      return 0;
    }
  }

  // As the R package's duration_table_indices(d, signed_zero = TRUE): the
  // distinct durations and each cell's index among them, the two signs of
  // zero kept apart; false when every duration is distinct. A table is
  // computed point by point, so the order of the distinct values does not
  // change a value.
  static bool duration_index(const double* d, std::size_t n, std::vector<double>& values,
                             std::vector<int>& map) {
    values.clear();
    map.assign(n, 0);
    std::map<double, int> seen;  // -0.0 == 0.0: zeros are kept apart below
    int zero[2] = {-1, -1};
    for (std::size_t i = 0; i < n; ++i) {
      const double x = d[i];
      int* slot = nullptr;
      if (x == 0.0) {
        slot = &zero[std::signbit(x) ? 1 : 0];
      } else {
        auto it = seen.find(x);
        if (it == seen.end())
          it = seen.emplace(x, -1).first;
        slot = &it->second;
      }
      if (*slot < 0) {
        *slot = static_cast<int>(values.size());
        values.push_back(x);
      }
      map[i] = *slot;
    }
    if (values.size() == n) {
      values.clear();
      map.clear();
      return false;
    }
    return true;
  }
};

}  // namespace answer
}  // namespace smkov

#endif  // SMKOV_ANSWER_H
