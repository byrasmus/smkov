#include "../inst/include/smkov/rate_file.h"

#include <Rcpp.h>

#include "../inst/include/smkov/rate_network.h"
#include "r_errors.h"
#include "r_ir_input.h"

// [[Rcpp::export(.sm_rate_file_limit, rng = false)]]
int sm_rate_file_limit() {
  return smkov::ir::kRateFileMaxBytes;
}

// [[Rcpp::export(.sm_encode_rate, rng = false)]]
Rcpp::RawVector sm_encode_rate(Rcpp::List graph, int out,
                               Rcpp::NumericVector captures){SM_R_ERRORS({
  const auto bytes =
      smkov::ir::encode_rate(smkov_r::ir_graph_from_r(graph), smkov_r::ir_id_from_r(out),
                             {captures.begin(), captures.end()});
  return Rcpp::RawVector(bytes.begin(), bytes.end());
})}

// [[Rcpp::export(.sm_encode_rate_network, rng = false)]]
Rcpp::RawVector
    sm_encode_rate_network(const std::vector<std::string>& inputs, const std::vector<int>& offsets,
                           const std::vector<int>& connections, const std::vector<double>& weights,
                           const std::vector<std::string>& activations, int output,
                           bool log_rate){SM_R_ERRORS({
      const auto bytes = smkov::ir::encode_rate_network(inputs, offsets, connections, weights,
                                                        activations, output, log_rate, true);
      return Rcpp::RawVector(bytes.begin(), bytes.end());
    })}

// [[Rcpp::export(.sm_decode_rate, rng = false)]]
Rcpp::List sm_decode_rate(Rcpp::RawVector bytes) {
  SM_R_ERRORS({
    const auto rate = smkov::ir::decode_rate(
        {reinterpret_cast<const char*>(RAW(bytes)), static_cast<std::size_t>(bytes.size())});
    const auto& graph = rate.g;
    Rcpp::List args(graph.size());
    Rcpp::CharacterVector names(graph.size(), NA_STRING);
    for (int id = 0; id < graph.size(); ++id) {
      Rcpp::IntegerVector indices(graph.args[id].begin(), graph.args[id].end());
      for (int& arg : indices)
        ++arg;
      args[id] = indices;
      if (graph.named[id])
        names[id] = graph.name[id];
    }
    return Rcpp::List::create(Rcpp::_["op"] = graph.op, Rcpp::_["args"] = args,
                              Rcpp::_["val"] = graph.val, Rcpp::_["name"] = names,
                              Rcpp::_["out"] = rate.out.front() + 1);
  })
}
