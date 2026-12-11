// Portable rate files for fitted linear predictors over named numeric columns.
#ifndef SMKOV_GLM_RATE_H
#define SMKOV_GLM_RATE_H

#include <smkov/glm/family.h>
#include <smkov/ir/rate_file.h>

#include <set>

namespace smkov::glm {

inline std::string encode_linear_rate(const FamilySpec& family,
                                      const std::vector<double>& coefficients,
                                      const std::vector<std::string>& columns, bool intercept) {
  if (coefficients.empty() || coefficients.size() != columns.size() + intercept)
    fail("Supply one name for every GLM predictor column.");

  ir::Graph graph;
  const auto number = [&](double value) { return graph.add("const", {}, value); };
  const auto finite_coefficient = [&](std::size_t column) {
    const double value = coefficients[column];
    return std::isnan(value) ? 0.0 : value;
  };
  int eta = number(intercept ? finite_coefficient(0) : 0.0);
  std::set<std::string> seen;
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const auto& name = columns[i];
    ir::detail::check_rate_name(name);
    if (!seen.insert(name).second)
      fail("GLM predictor column names must be distinct.");
    const double coefficient = finite_coefficient(i + intercept);
    if (coefficient == 0.0)
      continue;
    const int input = graph.add("leaf", {}, ir::missing_value(), name.c_str());
    eta = graph.add("+", {eta, graph.add("*", {number(coefficient), input})});
  }
  LinkKind link = family.link;
  if (link == LinkKind::kPower && family.link_power == 0.0)
    link = LinkKind::kLog;
  int rate = eta;
  switch (link) {
    case LinkKind::kIdentity:
      break;
    case LinkKind::kLog:
      rate = graph.add("exp", {eta});
      break;
    case LinkKind::kLogit: {
      const int exponential = graph.add("exp", {graph.add("neg", {graph.add("abs", {eta})})});
      const int denominator = graph.add("+", {number(1.0), exponential});
      const int positive = graph.add("/", {number(1.0), denominator});
      const int negative = graph.add("/", {exponential, denominator});
      rate = graph.add("ifelse", {graph.add(">=", {eta, number(0.0)}), positive, negative});
      break;
    }
    case LinkKind::kCloglog: {
      const int log_complement = graph.add("neg", {graph.add("exp", {eta})});
      rate = graph.add("neg", {graph.add("expm1", {log_complement})});
      break;
    }
    case LinkKind::kInverse:
      rate = graph.add("/", {number(1.0), eta});
      break;
    case LinkKind::kSqrt:
      rate = graph.add("*", {eta, eta});
      break;
    case LinkKind::kInvMuSq:
      rate = graph.add("/", {number(1.0), graph.add("sqrt", {eta})});
      break;
    case LinkKind::kPower:
      rate = graph.add("^", {eta, number(1.0 / family.link_power)});
      break;
    case LinkKind::kProbit:
    case LinkKind::kCauchit:
      fail("The %s link has no operation in the portable rate format.", link_kind_name(link));
  }
  return ir::encode_rate(graph, rate);
}

}  // namespace smkov::glm

#endif  // SMKOV_GLM_RATE_H
