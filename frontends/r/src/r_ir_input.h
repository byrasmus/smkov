#ifndef SMKOV_R_IR_INPUT_H
#define SMKOV_R_IR_INPUT_H

#include <Rcpp.h>
#include <smkov/ir/opt.h>

#include <limits>
#include <string>
#include <vector>

#include "r_errors.h"

namespace smkov_r {

inline int ir_id_from_r(int id, const char* missing = "internal: missing IR node id") {
  if (id == NA_INTEGER) {
    Rcpp::stop(std::string(missing));
  }
  return id - 1;
}

inline std::vector<int> ir_ids_from_r(const Rcpp::IntegerVector& ids,
                                      const char* missing = "internal: missing IR node id") {
  std::vector<int> out(ids.begin(), ids.end());
  for (int& id : out) {
    id = ir_id_from_r(id, missing);
  }
  return out;
}

inline smkov::ir::Graph ir_graph_from_r(const Rcpp::List& graph) {
  const Rcpp::CharacterVector op = graph["op"];
  const Rcpp::List args = graph["args"];
  const Rcpp::NumericVector val = graph["val"];
  const Rcpp::CharacterVector name = graph["name"];
  const R_xlen_t count = op.size();
  if (args.size() != count || val.size() != count || name.size() != count) {
    Rcpp::stop("internal: IR graph fields differ in length");
  }
  if (count > std::numeric_limits<int>::max()) {
    Rcpp::stop("internal: too many IR nodes");
  }

  smkov::ir::Graph result;
  SM_R_ERRORS(for (R_xlen_t node = 0; node < count; ++node) {
    const Rcpp::IntegerVector inputs = args[node];
    const auto ids = ir_ids_from_r(inputs, "internal: missing IR argument id");
    const bool named = !Rcpp::CharacterVector::is_na(name[node]);
    const std::string label = named ? std::string(name[node]) : std::string();
    const int id =
        result.add(std::string(op[node]), ids, val[node], named ? label.c_str() : nullptr);
    // Arguments, roots and cuts refer to the original positions in the R graph.
    if (id != node) {
      Rcpp::stop("internal: the IR graph repeats node %d", static_cast<int>(node) + 1);
    }
  })
  return result;
}

inline smkov::ir::StageConfig ir_stage_from_r(const Rcpp::List& stage) {
  smkov::ir::StageConfig out;
  out.active = true;
  out.stage_par_start = Rcpp::as<int>(stage["stage_par_start"]);
  out.b_data_col = Rcpp::as<int>(stage["b_data_col"]);
  out.cuts = ir_ids_from_r(Rcpp::as<Rcpp::IntegerVector>(stage["cuts"]));
  const auto duration = Rcpp::as<Rcpp::LogicalVector>(stage["cut_varies_d"]);
  out.cut_varies_d.resize(static_cast<std::size_t>(duration.size()));
  for (R_xlen_t i = 0; i < duration.size(); ++i) {
    out.cut_varies_d[static_cast<std::size_t>(i)] = duration[i] == TRUE ? 1 : 0;
  }
  return out;
}

}  // namespace smkov_r

#endif  // SMKOV_R_IR_INPUT_H
