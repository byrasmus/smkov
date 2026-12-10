// Borrow numeric columns for a linear predictor, with an optional implicit intercept.
#ifndef SMKOV_GLM_DENSE_H
#define SMKOV_GLM_DENSE_H

#include <smkov/glm/design.h>

namespace smkov::glm {

inline DesignMatrix dense_design(std::size_t rows, const std::vector<const double*>& columns,
                                 bool intercept = true) {
  const auto max_columns = static_cast<std::size_t>(std::numeric_limits<int>::max()) - intercept;
  if (columns.size() > max_columns)
    fail("Too many GLM design columns.");

  DesignMatrix design;
  design.n_rows = rows;
  design.n_terms = static_cast<int>(columns.size());
  design.n_cols = design.n_terms + intercept;
  design.has_intercept = intercept;
  design.intercept_col = intercept ? 0 : -1;
  design.blocks.resize(static_cast<std::size_t>(design.n_cols));
  if (intercept) {
    auto& block = design.blocks.front();
    block.kind = BlockKind::kIntercept;
    block.n_cols = 1;
  }
  for (int term = 0; term < design.n_terms; ++term) {
    const int column = term + intercept;
    auto& block = design.blocks[column];
    block.col_offset = column;
    block.n_cols = 1;
    block.term_index = term + 1;
    block.num_cols = {columns[term]};
  }
  return design;
}

}  // namespace smkov::glm

#endif  // SMKOV_GLM_DENSE_H
