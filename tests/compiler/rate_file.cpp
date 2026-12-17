#include <smkov/ir/rate_file.h>
#include <smkov/ir/rate_network.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ir = smkov::ir;

void check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void expect_rejected(const std::string& bytes) {
  try {
    ir::decode_rate(bytes);
  } catch (const smkov::error&) {
    return;
  }
  throw std::runtime_error("accepted a malformed rate file");
}

void check_round_trip() {
  ir::Graph graph;
  graph.add("leaf", {}, ir::missing_value(), "unused");
  const int age = graph.add("leaf", {}, ir::missing_value(), "age");
  const double tiny = std::numeric_limits<double>::denorm_min();
  const int coefficient = graph.add("const", {}, tiny);
  const int slope = graph.add("*", {coefficient, age});
  const int intercept = graph.add("const", {}, -0.0);
  const int out = graph.add("+", {intercept, slope});
  const std::string expected =
      "smkov-rate 1\n5\nconst -0\nconst 4.9406564584124654e-324\n"
      "leaf age\n* 2 3\n+ 1 4\n";
  const auto decoded = ir::decode_rate(expected);
  check(decoded.g.val[1] == tiny, "a subnormal coefficient was rounded away");
  check(std::signbit(decoded.g.val[0]), "signed zero was lost");
  check(ir::text(decoded.g, decoded.out) == ir::text(graph, {out}), "rate graph changed");
  check(ir::encode_rate(graph, out) == expected, "version 1 wire layout changed");
}

void check_network_connections() {
  const std::string bytes = ir::encode_rate_network({"age"}, {0, 1, 3}, {1, 1, 2}, {2, 3, 4},
                                                    {"identity", "identity"}, 3, false);
  const auto decoded = ir::decode_rate(bytes);
  const auto graph = ir::text(decoded.g, decoded.out);
  const std::vector<std::string> expected{"%1 = const(3)",  "%2 = leaf(age)", "%3 = *(%1, %2)",
                                          "%4 = const(4)",  "%5 = const(2)",  "%6 = *(%5, %2)",
                                          "%7 = *(%4, %6)", "%8 = +(%3, %7)", "out %8"};
  check(graph == expected, "the skip connection was omitted or the edge order changed");
  try {
    ir::encode_rate_network({"age"}, {0, 1}, {2}, {1}, {"identity"}, 2, false);
  } catch (const smkov::error&) {
    return;
  }
  throw std::runtime_error("accepted a forward network connection");
}

void check_file_io() {
  check(ir::is_json_prefix(" \t\r\n{\"learner\":{}}"), "is_json_prefix missed JSON");
  check(!ir::is_json_prefix("smkov-rate 1\n1\nconst 1\n"), "is_json_prefix matched smrate");
  check(!ir::is_json_prefix("   \n\t "), "is_json_prefix matched whitespace");

  const auto tmp =
      std::filesystem::temp_directory_path() / "smkov_test_rate_file_io.smrate";
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  const std::string payload1 = "smkov-rate 1\n1\nconst 1.5\n";
  const std::string payload2 = "smkov-rate 1\n1\nconst 2.5\n";
  ir::write_rate_file(tmp, payload1);
  check(!ir::is_json_file(tmp), "smrate misdetected as json");
  const auto r1 = ir::read_rate_file(tmp);
  check(r1.g.val[r1.out.front()] == 1.5, "read_rate_file payload1 mismatch");
  // Atomic overwrite of existing file.
  ir::write_rate_file(tmp, payload2);
  const auto r2 = ir::read_rate_file(tmp);
  check(r2.g.val[r2.out.front()] == 2.5, "read_rate_file overwrite mismatch");
  ir::write_rate_file(tmp, "  \n{\"xgboost\": 1}");
  check(ir::is_json_file(tmp), "json file not detected");
  std::filesystem::remove(tmp, ec);
}

}  // namespace

int main() {
  try {
    check_round_trip();
    check_network_connections();
    check_file_io();
    expect_rejected("smkov-rate 2\n1\nconst 1\n");
    expect_rejected("smkov-rate 1\n4294967296\n");
    expect_rejected("smkov-rate 1\n2\nconst 1\n");
    expect_rejected("smkov-rate 1\n2\nconst 1\n+ 1 2\n");
    expect_rejected("smkov-rate 1\n2\nconst 1\nsystem 1\n");
    expect_rejected("smkov-rate 1\n2\nleaf age\nsm_lookup 1 1\n");
    expect_rejected("smkov-rate 1\n1\nleaf age|system\n");
    expect_rejected("smkov-rate 1\n1\nconst 1e500\n");
    expect_rejected("smkov-rate 1\n1\nconst 1 trailing\n");
    expect_rejected("smkov-rate 1\n1\nconst 1\nconst 2\n");
    expect_rejected(std::string(ir::kRateFileMaxBytes + 1, ' '));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
