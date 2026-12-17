// Portable, single-output scalar expressions for fitted rates.
#ifndef SMKOV_RATE_FILE_H
#define SMKOV_RATE_FILE_H

#include <smkov/ir/lowering.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace smkov::ir {

inline constexpr int kRateFileMaxNodes = 4096;
inline constexpr int kRateFileMaxBytes = 1024 * 1024;

namespace detail {

inline constexpr std::string_view kRateFileHeader = "smkov-rate 1";

inline bool rate_input_name(std::string_view name) {
  const auto letter = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); };
  return !name.empty() && name.size() <= 128 && letter(name.front()) &&
         std::all_of(name.begin() + 1, name.end(), [&](char ch) {
           return letter(ch) || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.';
         });
}

inline std::size_t rate_arity(std::string_view op) {
  constexpr std::array<std::string_view, 14> unary{"neg",  "not",   "abs",     "exp",  "expm1",
                                                   "log",  "log1p", "sqrt",    "sin",  "cos",
                                                   "tanh", "floor", "ceiling", "trunc"};
  constexpr std::array<std::string_view, 15> binary{"+",  "-",  "*",  "/", "^", "<",    "<=",  ">",
                                                    ">=", "==", "!=", "&", "|", "pmin", "pmax"};
  if (std::find(unary.begin(), unary.end(), op) != unary.end())
    return 1;
  if (std::find(binary.begin(), binary.end(), op) != binary.end())
    return 2;
  if (op == "ifelse")
    return 3;
  fail("Rate file operation '%.*s' is unsupported. Export a supported scalar expression.",
       static_cast<int>(op.size()), op.data());
}

inline void check_rate_name(const std::string& name) {
  if (!rate_input_name(name))
    fail(
        "Rate input '%s' must start with an ASCII letter and use only letters, digits, dots "
        "and underscores (up to 128 characters).",
        name.c_str());
}

inline void check_rate_value(double value) {
  if (!std::isfinite(value))
    fail("Rate file constants must be finite. Check the fitted coefficients and offsets.");
}

inline int rate_index(std::istringstream& row, int lower, int upper) {
  std::string token;
  row >> token;
  int value = 0;
  const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || value < lower ||
      value > upper)
    fail("Invalid rate file node count or reference. Export the rate again.");
  return value;
}

inline void check_rate_row(std::istringstream& row) {
  if (row >> std::ws && !row.eof())
    fail("Unexpected fields in rate file. Export the rate again.");
}

inline void check_rate_operands(const Graph& graph, const std::string& op,
                                const std::vector<int>& args) {
  if (op == "sm_lookup") {
    if (args.size() < 2 || args.size() > kRateFileMaxNodes ||
        !std::all_of(args.begin() + 1, args.end(), [&](int id) { return graph.op[id] == "const"; }))
      fail("Rate file lookup requires an index and a nonempty table of fitted constants.");
    return;
  }
  if (args.size() != rate_arity(op))
    fail("Rate file operation '%s' has an unsupported number of operands.", op.c_str());
}

inline int read_rate_node(Graph& graph, const std::string& line, const std::vector<int>& ids) {
  std::istringstream row(line);
  row.imbue(std::locale::classic());
  std::string op;
  if (!(row >> op))
    fail("Missing rate file node. Export the rate again.");
  if (op == "leaf") {
    std::string name;
    row >> name;
    check_rate_name(name);
    check_rate_row(row);
    return graph.add(op, {}, missing_value(), name.c_str());
  }
  if (op == "const") {
    double value = 0;
    if (!(row >> value))
      fail("Invalid rate file constant. Export the rate again.");
    check_rate_value(value);
    check_rate_row(row);
    return graph.add(op, {}, value);
  }
  std::vector<int> args;
  if (op == "sm_lookup") {
    while (row >> std::ws && !row.eof()) {
      if (args.size() >= kRateFileMaxNodes)
        fail("Rate file lookup has too many entries. Export a smaller fitted model.");
      args.push_back(ids[rate_index(row, 1, static_cast<int>(ids.size())) - 1]);
    }
    check_rate_operands(graph, op, args);
  } else {
    args.resize(rate_arity(op));
    for (int& arg : args)
      arg = ids[rate_index(row, 1, static_cast<int>(ids.size())) - 1];
    check_rate_row(row);
  }
  return graph.add(op, args);
}

}  // namespace detail

// Persist the reachable nodes in operand order. R environment leaves, when
// supplied, become constants with their values at export time.
inline std::string encode_rate(const Graph& graph, int out,
                               const std::vector<double>& captures = {}) {
  const auto nodes = part_order(graph, {out});
  if (nodes.size() > kRateFileMaxNodes)
    fail("Rate file exceeds %d nodes. Export a smaller fitted model.", kRateFileMaxNodes);
  std::ostringstream file;
  file.imbue(std::locale::classic());
  file << detail::kRateFileHeader << '\n' << nodes.size() << '\n';
  std::vector<int> ids(graph.size());
  int position = 0;
  for (int node : nodes) {
    ids[node] = ++position;
    const auto& op = graph.op[node];
    if (op == "const" || op == "ext") {
      if (op == "ext" && static_cast<std::size_t>(node) >= captures.size())
        fail("Rate file has an unfrozen environment value. Supply its value at export.");
      const double value = op == "const" ? graph.val[node] : captures[node];
      detail::check_rate_value(value);
      file << "const " << format17(value);
    } else if (op == "leaf") {
      detail::check_rate_name(graph.name[node]);
      file << "leaf " << graph.name[node];
    } else {
      detail::check_rate_operands(graph, op, graph.args[node]);
      file << op;
      for (int arg : graph.args[node])
        file << ' ' << ids[arg];
    }
    file << '\n';
    if (file.tellp() > kRateFileMaxBytes)
      fail("Rate file exceeds %d bytes. Export a smaller fitted model.", kRateFileMaxBytes);
  }
  return file.str();
}

// The last row is the result. Untrusted rows are validated before they enter the IR.
inline Trace decode_rate(std::string_view bytes) {
  if (bytes.size() > kRateFileMaxBytes)
    fail("Rate file exceeds %d bytes. Export a smaller fitted model.", kRateFileMaxBytes);
  std::istringstream file{std::string(bytes)};
  std::string line;
  if (!std::getline(file, line) || line != detail::kRateFileHeader)
    fail("Unknown rate file header or version. Use a smkov-rate version 1 file.");
  std::getline(file, line);
  std::istringstream count_row(line);
  const int count = detail::rate_index(count_row, 1, kRateFileMaxNodes);
  detail::check_rate_row(count_row);
  Trace rate;
  std::vector<int> ids;
  ids.reserve(count);
  for (int node = 0; node < count; ++node) {
    if (!std::getline(file, line))
      fail("Truncated rate file. Export the rate again.");
    ids.push_back(detail::read_rate_node(rate.g, line, ids));
  }
  if (file >> std::ws && !file.eof())
    fail("Unexpected rows in rate file. Export the rate again.");
  const auto nodes = reachable(rate.g, {ids.back()});
  if (nodes.size() == static_cast<std::size_t>(rate.g.size())) {
    rate.out = {ids.back()};
    return rate;
  }
  Trace compact;
  std::vector<int> remap(rate.g.size());
  for (int id : nodes) {
    auto args = rate.g.args[id];
    for (int& arg : args)
      arg = remap[arg];
    remap[id] = compact.g.add(rate.g.op[id], args, rate.g.val[id],
                              rate.g.named[id] ? rate.g.name[id].c_str() : nullptr);
  }
  compact.out = {remap[ids.back()]};
  return compact;
}

// True when the first non-whitespace byte of `bytes` is `{` (e.g. XGBoost JSON).
inline bool is_json_prefix(std::string_view bytes) {
  for (char ch : bytes) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    return ch == '{';
  }
  return false;
}

// Peek up to 64 bytes from `path` to detect whether it holds JSON (e.g. XGBoost).
inline bool is_json_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    fail("Cannot open rate file '%s'.", path.u8string().c_str());
  }
  char prefix[64];
  stream.read(prefix, sizeof(prefix));
  return is_json_prefix({prefix, static_cast<std::size_t>(stream.gcount())});
}

// Read a bounded rate file from disk and decode it.
inline Trace read_rate_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    fail("Cannot open rate file '%s'.", path.u8string().c_str());
  }
  std::string bytes(static_cast<std::size_t>(kRateFileMaxBytes) + 1u, '\0');
  stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  bytes.resize(static_cast<std::size_t>(stream.gcount()));
  return decode_rate(bytes);
}

// Atomically write a rate file (write temp sibling, then rename into place).
inline void write_rate_file(const std::filesystem::path& path, std::string_view bytes) {
  static std::atomic<unsigned int> sequence{0};
  const auto parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto temp = parent / (".smkov-rate-" + std::to_string(tick) + "-" +
                              std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
  std::error_code ec;
  try {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) {
      fail("Cannot replace rate file '%s'. Check that the destination is writable.",
           path.u8string().c_str());
    }
    if (!bytes.empty()) {
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    out.close();
    if (!out) {
      fail("Cannot replace rate file '%s'. Check that the destination is writable.",
           path.u8string().c_str());
    }
    std::filesystem::rename(temp, path, ec);
    if (ec) {
      std::filesystem::remove(temp, ec);
      fail("Cannot replace rate file '%s'. Check that the destination is writable.",
           path.u8string().c_str());
    }
  } catch (...) {
    std::filesystem::remove(temp, ec);
    throw;
  }
}

}  // namespace smkov::ir

#endif  // SMKOV_RATE_FILE_H
