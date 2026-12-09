// Lower a fitted feed-forward network to a portable scalar rate.
#ifndef SMKOV_RATE_NETWORK_H
#define SMKOV_RATE_NETWORK_H

#include <set>
#include <string>
#include <vector>

#include <smkov/ir/rate_file.h>

namespace smkov::ir {

namespace detail {

inline int activate_rate_unit(Graph& graph, int input, const std::string& kind) {
  if (kind == "identity")
    return input;
  if (kind == "tanh")
    return graph.add("tanh", {input});
  const int zero = graph.add("const", {}, 0.0);
  if (kind == "relu")
    return graph.add("pmax", {input, zero});
  if (kind != "sigmoid" && kind != "nnet_sigmoid")
    fail("Unsupported fitted network activation '%s'.", kind.c_str());

  const int one = graph.add("const", {}, 1.0);
  const int exponential = graph.add("exp", {graph.add("neg", {input})});
  const int sigmoid = graph.add("/", {one, graph.add("+", {one, exponential})});
  if (kind == "sigmoid")
    return sigmoid;
  // nnet's fitted predictor saturates beyond these boundaries.
  constexpr double kNnetSaturation = 15.0;
  const int lower = graph.add("<", {input, graph.add("const", {}, -kNnetSaturation)});
  const int upper = graph.add(">", {input, graph.add("const", {}, kNnetSaturation)});
  return graph.add("ifelse", {lower, zero, graph.add("ifelse", {upper, one, sigmoid})});
}

}  // namespace detail

// Use unit zero for the bias and units 1..inputs.size() for the features.
// Each later unit reads only earlier units. offsets indexes connections in
// fitting-library order, which preserves the order of the weighted sum.
inline std::string encode_rate_network(const std::vector<std::string>& inputs,
                                       const std::vector<int>& offsets,
                                       const std::vector<int>& sources,
                                       const std::vector<double>& weights,
                                       const std::vector<std::string>& activations, int output,
                                       bool log_rate, bool start_at_zero = false) {
  if (inputs.empty() || inputs.size() > kRateFileMaxNodes ||
      activations.size() > kRateFileMaxNodes - inputs.size() || weights.size() > kRateFileMaxNodes)
    fail("Export a fitted network with at least one feature and fewer units or weights.");
  if (offsets.size() != activations.size() + 1 || offsets.front() != 0 ||
      offsets.back() != static_cast<int>(weights.size()) || sources.size() != weights.size() ||
      !std::is_sorted(offsets.begin(), offsets.end()))
    fail("Invalid fitted network connections. Supply one ordered range of weights per unit.");
  if (output <= 0 || static_cast<std::size_t>(output) > inputs.size() + activations.size())
    fail("The fitted network must have a valid scalar output unit.");

  Graph graph;
  const int zero = graph.add("const", {}, 0.0);
  std::vector<int> nodes{graph.add("const", {}, 1.0)};
  std::set<std::string> seen;
  for (const auto& name : inputs) {
    detail::check_rate_name(name);
    if (!seen.insert(name).second)
      fail("The fitted network input names must be distinct.");
    nodes.push_back(graph.add("leaf", {}, missing_value(), name.c_str()));
  }
  for (std::size_t unit = 0; unit < activations.size(); ++unit) {
    int total = start_at_zero ? zero : -1;
    for (int edge = offsets[unit]; edge < offsets[unit + 1]; ++edge) {
      const int source = sources[edge];
      if (source < 0 || static_cast<std::size_t>(source) >= nodes.size())
        fail("A fitted network connection must refer to the bias or to an earlier unit.");
      const double weight = weights[edge];
      detail::check_rate_value(weight);
      const int parameter = graph.add("const", {}, weight);
      const int term = source == 0     ? parameter
                       : weight == 1.0 ? nodes[source]
                                       : graph.add("*", {parameter, nodes[source]});
      total = total < 0 ? term : graph.add("+", {total, term});
    }
    nodes.push_back(detail::activate_rate_unit(graph, total < 0 ? zero : total, activations[unit]));
    if (graph.size() > kRateFileMaxNodes)
      fail("Rate file exceeds %d nodes. Export a smaller fitted network.", kRateFileMaxNodes);
  }
  const int result = log_rate ? graph.add("exp", {nodes[output]}) : nodes[output];
  return encode_rate(graph, result);
}

}  // namespace smkov::ir

#endif  // SMKOV_RATE_NETWORK_H
