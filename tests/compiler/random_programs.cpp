// Random IR programs against a reference that evaluates one node at a time.
//
// The machine code and the portable bytecode evaluator share the lowering, so
// they can agree on a wrong number. The reference shares none of it: no fused
// products, no split into a prologue and a loop, no registers and no lanes.
// The programs mix values shared by several nodes, more live values than
// vector registers, tables, dot products, NaN, infinities and signed zeros,
// over lengths on both sides of the vector width.
//
//   smkov_random_programs [programs] [first seed]
//
// The defaults are a quick regression check. After a change to the lowering,
// the emitters or the evaluator, run some thousand programs as well. A failure
// prints the seed and the program; run `1 <seed>` to repeat it. Among some ten
// thousand programs an answer can still hang on the last digit of two sums that
// are compared with each other: look at the program before you search for a bug.

#include <smkov/ir/lowering.h>
#include <smkov/jit/jit.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ir = smkov::ir;
namespace jit = smkov::jit;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kTolerance = 1e-8;
constexpr int kMaxReported = 5;

const std::vector<std::string> kDataNames{"x", "y"};
const std::vector<std::string> kParamNames{"p", "w"};
const double kData[2] = {0.7, -1.25};

const std::vector<double> kDurations{0.0,  0.25, 1.0,   -1.5, 3.75, kNaN, kInf, -kInf, -0.0, 40.0,
                                     1e-9, 2.0,  800.0, 0.5,  -3.0, 7.0,  1e5,  0.1,   2.5};
const std::vector<double> kTimes(kDurations.rbegin(), kDurations.rend());
constexpr double kRowTime = 0.6;

std::vector<double> parameter_values(int length) {
  std::vector<double> values;
  for (int i = 0; i < length; ++i)
    values.push_back(0.07 * (i % 11) - 0.3);
  return values;
}
const std::vector<double> kParamP = parameter_values(16);
const std::vector<double> kParamW = parameter_values(64);

// The parameter block of a compiled function: offsets, values and, for the
// portable evaluator, the bytecode.
std::vector<double> parameter_block(const std::vector<double>* bytecode) {
  std::vector<double> block;
  if (bytecode != nullptr)
    block.push_back(0.0);
  const double first = static_cast<double>(block.size() + 2);
  block.push_back(first);
  block.push_back(first + static_cast<double>(kParamP.size()));
  block.insert(block.end(), kParamP.begin(), kParamP.end());
  block.insert(block.end(), kParamW.begin(), kParamW.end());
  if (bytecode != nullptr) {
    block[0] = static_cast<double>(block.size());
    block.insert(block.end(), bytecode->begin(), bytecode->end());
  }
  return block;
}

// ---- Reference --------------------------------------------------------------

using Unary = double (*)(double);
using Binary = double (*)(double, double);

bool either_nan(double a, double b) {
  return std::isnan(a) || std::isnan(b);
}

// Results of these operations are exact or rounded once by the C library.
const std::map<std::string, Unary> kRoundedUnary{{"sqrt", [](double a) { return std::sqrt(a); }},
                                                 {"exp", [](double a) { return std::exp(a); }},
                                                 {"expm1", [](double a) { return std::expm1(a); }},
                                                 {"log", [](double a) { return std::log(a); }},
                                                 {"log1p", [](double a) { return std::log1p(a); }},
                                                 {"sin", [](double a) { return std::sin(a); }},
                                                 {"cos", [](double a) { return std::cos(a); }},
                                                 {"tanh", [](double a) { return std::tanh(a); }}};
const std::map<std::string, Unary> kExactUnary{
    {"neg", [](double a) { return -a; }},
    {"abs", [](double a) { return std::fabs(a); }},
    {"floor", [](double a) { return std::floor(a); }},
    {"ceiling", [](double a) { return std::ceil(a); }},
    {"trunc", [](double a) { return std::trunc(a); }},
    {"not", [](double a) { return std::isnan(a) ? kNaN : double(a == 0.0); }}};
const std::map<std::string, Binary> kRoundedBinary{
    {"+", [](double a, double b) { return a + b; }},
    {"-", [](double a, double b) { return a - b; }},
    {"*", [](double a, double b) { return a * b; }},
    {"/", [](double a, double b) { return a / b; }},
    {"^", [](double a, double b) { return std::pow(a, b); }}};
const std::map<std::string, Binary> kExactBinary{
    {"pmin", [](double a, double b) { return either_nan(a, b) ? kNaN : std::min(a, b); }},
    {"pmax", [](double a, double b) { return either_nan(a, b) ? kNaN : std::max(a, b); }},
    {"<", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a < b); }},
    {"<=", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a <= b); }},
    {">", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a > b); }},
    {">=", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a >= b); }},
    {"==", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a == b); }},
    {"!=", [](double a, double b) { return either_nan(a, b) ? kNaN : double(a != b); }},
    // R's three-valued logic: a known operand can decide the answer alone.
    {"&", [](double a,
             double b) { return a == 0.0 || b == 0.0 ? 0.0 : (either_nan(a, b) ? kNaN : 1.0); }},
    {"|", [](double a, double b) {
       const bool known_true = (!std::isnan(a) && a != 0.0) || (!std::isnan(b) && b != 0.0);
       return known_true ? 1.0 : (either_nan(a, b) ? kNaN : 0.0);
     }}};

// a - q * b, with the product rounded first or not.
double remainder(double a, double q, double b, bool fused) {
  if (fused)
    return std::fma(-q, b, a);
  const volatile double product = q * b;
  return a - product;
}
// R's %% and %/%. A fused product moves 3 %% 0.1 from 0 to almost 0.1: either
// answer is right to rounding. For divisors and quotients beyond 2^52, and for
// quotients below one, R uses the numbers themselves and not the product.
constexpr double kWhole = 4503599627370496.0;
double modulo(double a, double b, bool fused) {
  if (std::isfinite(a) && std::fabs(b) > kWhole && std::fabs(a) <= std::fabs(b)) {
    if (std::fabs(a) == std::fabs(b))
      return 0.0;
    return a != 0.0 && (a < 0.0) != (b < 0.0) ? a + b : a;
  }
  const double rest = remainder(a, std::floor(a / b), b, fused);
  return remainder(rest, std::floor(rest / b), b, fused);
}
double integer_quotient(double a, double b, bool fused) {
  const double q = a / b;
  if (std::fabs(q) < 1.0)
    return a != 0.0 && (a < 0.0) != (b < 0.0) ? -1.0 : 0.0;
  return b == 0.0 || !std::isfinite(q) || std::fabs(q) > kWhole
             ? q
             : std::floor(q) + std::floor(remainder(a, std::floor(q), b, fused) / b);
}

double leaf_value(const std::string& name, double t, double d) {
  if (name == "t")
    return t;
  if (name == "d")
    return d;
  if (name == "x")
    return kData[0];
  if (name == "y")
    return kData[1];
  const std::size_t index = static_cast<std::size_t>(std::atoi(name.c_str() + 2) - 1);
  return name[0] == 'p' ? kParamP[index] : kParamW[index];
}

// Clamped table look-up at position args[0] in args[1], args[2], ...
double table_value(const std::vector<double>& args, bool interpolate) {
  const double at = args[0];
  const int last = static_cast<int>(args.size()) - 2;
  if (std::isnan(at))
    return at;
  if (at <= 0.0)
    return args[1];
  if (at >= last)
    return args.back();
  const double below = std::floor(at);
  const std::size_t i = static_cast<std::size_t>(below) + 1;
  return interpolate ? args[i] + (at - below) * (args[i + 1] - args[i]) : args[i];
}

// One node from its operands. `rounded` tells whether the result was rounded.
double node_value(const std::string& op, const std::vector<double>& args, bool fused,
                  bool* rounded) {
  *rounded = false;
  if (const auto unary = kExactUnary.find(op); unary != kExactUnary.end())
    return unary->second(args[0]);
  if (const auto binary = kExactBinary.find(op); binary != kExactBinary.end())
    return binary->second(args[0], args[1]);
  if (op == "ifelse")
    return std::isnan(args[0]) ? kNaN : (args[0] != 0.0 ? args[1] : args[2]);
  if (op == "sm_lookup")
    return table_value(args, false);
  if (op == "%/%")
    return integer_quotient(args[0], args[1], fused);
  *rounded = true;
  if (op == "%%")
    return modulo(args[0], args[1], fused);
  if (op == "sm_interp")
    return table_value(args, true);
  if (op == "dot") {
    const std::size_t length = args.size() / 2;
    double sum = 0.0;
    for (std::size_t i = 0; i < length; ++i)
      sum += args[i] * args[length + i];
    return sum;
  }
  if (const auto unary = kRoundedUnary.find(op); unary != kRoundedUnary.end())
    return unary->second(args[0]);
  return kRoundedBinary.at(op)(args[0], args[1]);
}

// Whether a sum is all rounding: its terms cancel to the last digits.
bool cancels(const std::string& op, const std::vector<double>& args, double sum) {
  double size = 0.0;
  if (op == "dot") {
    for (std::size_t i = 0; i < args.size() / 2; ++i)
      size += std::fabs(args[i] * args[i + args.size() / 2]);
  } else if (op == "+" || op == "-") {
    size = std::fabs(args[0]) + std::fabs(args[1]);
  }
  return std::fabs(sum) < 1e-14 * size;
}

// Every node of the graph at one point. `noise` perturbs every rounded result and the terms of every dot product,
// relative to their size. It also takes the other right answer now and then:
// fused products in %% and %/%, and zero for a sum that cancels.
std::vector<double> reference(const ir::Graph& graph, double t, double d, double noise,
                              std::mt19937& rng) {
  const auto perturb = [&](double* x) {
    *x *= 1.0 + noise * (static_cast<double>(rng() % 2001) / 1000.0 - 1.0);
  };
  std::vector<double> value(static_cast<std::size_t>(graph.size()));
  for (std::size_t node = 0; node < value.size(); ++node) {
    const std::string& op = graph.op[node];
    if (op == "const") {
      value[node] = graph.val[node];
      continue;
    }
    if (op == "leaf") {
      value[node] = leaf_value(graph.name[node], t, d);
      continue;
    }
    std::vector<double> args;
    for (const int arg : graph.args[node])
      args.push_back(value[static_cast<std::size_t>(arg)]);
    for (std::size_t i = 0; op == "dot" && noise != 0.0 && i < args.size() / 2; ++i)
      perturb(&args[i]);
    bool rounded = false;
    const bool other = noise != 0.0 && rng() % 2 == 0;
    value[node] = node_value(op, args, other, &rounded);
    if (other && cancels(op, args, value[node]))
      value[node] = 0.0;
    if (rounded && noise != 0.0)
      perturb(&value[node]);
  }
  return value;
}

bool agrees(double a, double b, double tolerance) {
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b);
  return a == b || std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b)) ||
         std::fabs(a - b) < 1e-13;
}

// ---- Programs ---------------------------------------------------------------

const std::vector<std::string> kUnaryOps{"neg", "abs", "sqrt", "exp",   "expm1",   "log",   "log1p",
                                         "sin", "cos", "tanh", "floor", "ceiling", "trunc", "not"};
const std::vector<std::string> kBinaryOps{
    "+", "-",  "*", "/",  "+",  "*",  "pmin", "pmax", "%%", "%/%",
    "<", "<=", ">", ">=", "==", "!=", "&",    "|",    "^"};

struct Program {
  ir::Graph graph;
  std::vector<int> outputs;
};

class Generator {
 public:
  explicit Generator(unsigned seed) : rng_(seed) {
    for (const char* name : {"d", "t", "x", "y", "p[1]", "p[2]", "p[3]"})
      inputs_.push_back(leaf(name));
    for (const double value : {0.0, 1.0, -0.5, 2.0, 3.0, 0.37})
      inputs_.push_back(graph_.add("const", {}, value));
  }

  // `crowded` programs keep half of their values live to the end.
  Program run(bool crowded) {
    const int size = crowded ? 60 + pick(60) : 4 + pick(24);
    for (int i = 0; i < size; ++i)
      nodes_.push_back(next_node());
    int out = nodes_.back();
    for (std::size_t i = nodes_.size(); crowded && i-- > 0;) {
      if (i % 2 == 0)
        out = graph_.add(i % 3 ? "+" : "pmax", {out, nodes_[i]});
    }
    return {graph_, {out, nodes_.front(), nodes_[nodes_.size() / 2]}};
  }

 private:
  int pick(int count) {
    return static_cast<int>(rng_() % static_cast<unsigned>(count));
  }
  int one_of(const std::vector<int>& ids) {
    return ids[static_cast<std::size_t>(pick(static_cast<int>(ids.size())))];
  }
  const char* one_of(const std::vector<std::string>& ops) {
    return ops[static_cast<std::size_t>(pick(static_cast<int>(ops.size())))].c_str();
  }
  int leaf(const std::string& name) {
    return graph_.add("leaf", {}, ir::missing_value(), name.c_str());
  }
  int operand() {
    return nodes_.empty() || pick(4) == 0 ? one_of(inputs_) : one_of(nodes_);
  }

  int next_node() {
    const int kind = pick(100);
    if (kind < 30)
      return graph_.add(one_of(kUnaryOps), {operand()});
    if (kind < 74)
      return graph_.add(one_of(kBinaryOps), {operand(), operand()});
    if (kind < 82)
      return graph_.add("ifelse", {operand(), operand(), operand()});
    return kind < 90 ? layer() : table();
  }

  // Dot products of the same values with consecutive weights.
  int layer() {
    const int length = 2 + pick(9);
    const int width = 1 + pick(5);
    std::vector<int> values;
    for (int i = 0; i < length; ++i)
      values.push_back(operand());
    int out = -1;
    for (int row = 0; row < width; ++row) {
      if (out >= 0)
        nodes_.push_back(out);
      std::vector<int> args = values;
      for (int i = 0; i < length; ++i)
        args.push_back(leaf("w[" + std::to_string(row * length + i + 1) + "]"));
      out = graph_.add("dot", args);
    }
    return out;
  }

  // A table of parameters, or now and then of computed values.
  int table() {
    const bool computed = pick(8) == 0;
    const int length = 2 + pick(6);
    std::vector<int> args{operand()};
    for (int i = 0; i < length; ++i)
      args.push_back(computed ? operand() : leaf("p[" + std::to_string(i + 2) + "]"));
    return graph_.add(pick(2) ? "sm_lookup" : "sm_interp", args);
  }

  std::mt19937 rng_;
  ir::Graph graph_;
  std::vector<int> inputs_;
  std::vector<int> nodes_;
};

// ---- Comparison -------------------------------------------------------------

struct Tally {
  long long compared = 0;
  long long undecided = 0;
  long long wrong = 0;
  long long machine_code = 0;
  long long varying = 0;        // machine code that reads an input
  long long by_individual = 0;  // machine code that also runs over individuals
};

// Whether an output reads the time, the duration or the data.
bool reads_input(const ir::Graph& graph, int out) {
  if (graph.op[out] == "leaf" && !ir::has_index(graph.name[out]))
    return true;
  return std::any_of(graph.args[out].begin(), graph.args[out].end(),
                     [&](int argument) { return reads_input(graph, argument); });
}

// A time and a duration with the reference value of every node.
struct Point {
  double t;
  double d;
  std::vector<double> expected;
};

class Comparison {
 public:
  Comparison(const Program& program, unsigned seed, Tally* tally)
      : program_(program), seed_(seed), tally_(tally) {
    std::mt19937 unused;
    for (std::size_t k = 0; k < kDurations.size(); ++k) {
      const double d = kDurations[k];
      const double time = kTimes[k];
      row_.push_back({kRowTime, d, reference(program.graph, kRowTime, d, 0.0, unused)});
      points_.push_back({time, d, reference(program.graph, time, d, 0.0, unused)});
    }
  }

  void run(bool use_jit) {
    const auto module =
        jit::compile(program_.graph, program_.outputs[0], kDataNames, kParamNames, use_jit);
    const auto multi =
        jit::compile_multi(program_.graph, program_.outputs, kDataNames, kParamNames, use_jit);
    if (!module || !module->ok() || !multi || !multi->ok()) {
      report("does not compile", row_[0], kNaN, kNaN);
      return;
    }
    tally_->machine_code += module->is_jit();
    const std::string path = module->is_jit() ? "machine code" : "bytecode";
    const std::vector<double> single_block =
        parameter_block(module->is_jit() ? nullptr : &module->bytecode());
    const std::vector<double> plain_block = parameter_block(nullptr);
    for (const int n : {1, 3, 5, 19}) {
      const std::size_t count = static_cast<std::size_t>(n);
      std::vector<double> row(count);
      std::vector<double> points(count);
      std::vector<double> outputs(count * program_.outputs.size());
      module->row_fn()(kRowTime, kDurations.data(), n, kData, single_block.data(), row.data());
      module->points_fn()(kTimes.data(), kDurations.data(), n, kData, single_block.data(),
                          points.data());
      multi->eval(kRowTime, kDurations.data(), n, kData, plain_block.data(), outputs.data(), n);
      for (std::size_t k = 0; k < count; ++k) {
        compare(path + ", row", 0, row_[k], row[k]);
        compare(path + ", points", 0, points_[k], points[k]);
        for (std::size_t out = 0; out < program_.outputs.size(); ++out)
          compare(path + ", several outputs", out, row_[k], outputs[out * count + k]);
      }
    }
    tally_->varying += module->is_jit() && reads_input(program_.graph, program_.outputs[0]);
    if (module->x_batch_fn() != nullptr) {
      ++tally_->by_individual;
      run_by_individual(module->x_batch_fn(), single_block);
    }
  }

 private:
  // Each point is an individual, with its own time and duration and the same data.
  void run_by_individual(smkov::sm_row_fn function, const std::vector<double>& block) {
    const std::size_t padded = (kDurations.size() + 3) / 4 * 4;
    const std::size_t data_count = kDataNames.size();
    std::vector<double> columns((data_count + 2) * jit::kXBatchTile, kNaN);
    for (std::size_t k = 0; k < padded; ++k) {
      const std::size_t point = std::min(k, kDurations.size() - 1);
      for (std::size_t column = 0; column < data_count; ++column)
        columns[column * jit::kXBatchTile + k] = kData[column];
      columns[data_count * jit::kXBatchTile + k] = kTimes[point];
      columns[(data_count + 1) * jit::kXBatchTile + k] = kDurations[point];
    }
    std::vector<double> values(padded);
    function(kNaN, columns.data(), static_cast<int>(padded), nullptr, block.data(), values.data());
    for (std::size_t k = 0; k < kDurations.size(); ++k)
      compare("machine code, individuals", 0, points_[k], values[k]);
  }

  // Where rounding alone moves the reference (a comparison of two nearly equal
  // numbers, say), every answer within rounding is right: skip the point.
  bool rounding_decides(std::size_t node, const Point& at) {
    std::mt19937 rng(7);
    for (const double noise : {1e-15, 1e-12}) {
      for (int trial = 0; trial < 6; ++trial) {
        const std::vector<double> moved = reference(program_.graph, at.t, at.d, noise, rng);
        if (!agrees(at.expected[node], moved[node], 0.1 * kTolerance))
          return true;
      }
    }
    return false;
  }

  void compare(const std::string& path, std::size_t output, const Point& at, double actual) {
    const std::size_t node = static_cast<std::size_t>(program_.outputs[output]);
    if (agrees(at.expected[node], actual, kTolerance)) {
      ++tally_->compared;
    } else if (rounding_decides(node, at)) {
      ++tally_->undecided;
    } else {
      ++tally_->compared;
      report(path, at, actual, at.expected[node]);
    }
  }

  void report(const std::string& path, const Point& at, double actual, double expected) {
    if (++tally_->wrong > kMaxReported)
      return;
    std::printf("FAILED: seed %u, %s, t = %g, d = %g: %.17g instead of %.17g\n", seed_,
                path.c_str(), at.t, at.d, actual, expected);
    if (reported_)
      return;
    reported_ = true;
    for (const std::string& line : ir::text(program_.graph, program_.outputs))
      std::printf("  %s\n", line.c_str());
  }

  const Program& program_;
  unsigned seed_;
  Tally* tally_;
  std::vector<Point> row_;
  std::vector<Point> points_;
  bool reported_ = false;
};

}  // namespace

int main(int argc, char** argv) {
  const int programs = argc > 1 ? std::atoi(argv[1]) : 1000;
  const unsigned first_seed = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 1000u;
  Tally tally;
  int not_lowered = 0;
  for (int i = 0; i < programs; ++i) {
    const unsigned seed = first_seed + static_cast<unsigned>(i);
    const Program program = Generator(seed).run(seed % 3 == 0);
    Comparison comparison(program, seed, &tally);
    for (const bool use_jit : {true, false})
      comparison.run(use_jit);
    // The whole function would hide a shared table that could not be built.
    ir::Trace trace;
    trace.g = program.graph;
    trace.out = {program.outputs[0]};
    const ir::Lowered lowered = ir::lower(trace, {"t", "d", "x", "y", "p", "w"}, kDataNames, false);
    if (!lowered.failure.empty()) {
      ++not_lowered;
      std::printf("FAILED: seed %u, shared tables: %s\n", seed, lowered.failure.c_str());
    }
  }
  std::printf(
      "%d programs (%lld as machine code): %lld values compared, %lld left to rounding, "
      "%lld wrong\n",
      programs, tally.machine_code, tally.compared, tally.undecided, tally.wrong);
  // A run that compares nothing, or only the bytecode, would pass silently.
  const bool covered = tally.compared > 10 * tally.undecided;
  if (!covered)
    std::printf("FAILED: rounding decides too many of the programs\n");
  const bool compiled = tally.machine_code > 0 || !jit::jit_available();
  if (!compiled)
    std::printf("FAILED: no program ran as machine code\n");
  // A few programs lose their inputs when a condition is constant.
  const bool batched = 20 * tally.by_individual >= 19 * tally.varying;
  if (!batched)
    std::printf("FAILED: only %lld of %lld programs ran over individuals\n", tally.by_individual,
                tally.varying);
  return programs > 0 && covered && compiled && batched && not_lowered == 0 && tally.wrong == 0 ? 0
                                                                                                : 1;
}
