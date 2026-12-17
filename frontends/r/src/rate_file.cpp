#include <Rcpp.h>
#include <smkov/ir/rate_file.h>
#include <smkov/ir/rate_network.h>

#include "r_errors.h"
#include "r_ir_input.h"

// [[Rcpp::export(.sm_is_json_file, rng = false)]]
bool sm_is_json_file(std::string path) {
  SM_R_ERRORS(return smkov::ir::is_json_file(std::filesystem::u8path(path));)
}

// [[Rcpp::export(.sm_write_rate_file, rng = false)]]
void sm_write_rate_file(std::string path, Rcpp::RawVector bytes) {
  SM_R_ERRORS(smkov::ir::write_rate_file(
      std::filesystem::u8path(path),
      {reinterpret_cast<const char*>(RAW(bytes)), static_cast<std::size_t>(bytes.size())});)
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

// [[Rcpp::export(.sm_read_rate_file, rng = false)]]
Rcpp::List sm_read_rate_file(std::string path) {
  SM_R_ERRORS({
    const auto rate = smkov::ir::read_rate_file(std::filesystem::u8path(path));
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
