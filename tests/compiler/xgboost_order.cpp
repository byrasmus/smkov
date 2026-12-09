#include <smkov/xgboost/codegen.h>

#include <cstdio>

namespace xgb = smkov::xgboost;

int main() {
  const double children[] = {1, -1, -1};
  const double right[] = {2, -1, -1};
  const double feature[] = {0, 0, 0};
  const double dynamic[] = {0.5, 1, 2};
  const double leaf[] = {-1};
  // The first leaf rounds away when added to 2^24. Moving either
  // constant tree before the duration tree changes that float32 result.
  constexpr double base = 16777216;
  const double cancel[] = {-base};
  const double tail[] = {0.25};
  const std::vector<xgb::Tree> trees{{children, right, feature, feature, dynamic, 3, 0},
                                     {leaf, leaf, feature, feature, cancel, 1, 0},
                                     {leaf, leaf, feature, feature, tail, 1, 0}};
  const auto model = xgb::build_forest(trees, {"d"}, base, false, "test forest");
  const double time[] = {0, 0, 0, 0};
  const double duration[] = {0, 0.25, 0.5, 0.75};
  const double expected[] = {0.25, 0.25, 2.25, 2.25};
  const double dummy = 0;
  double rows[4];
  double points[4];
  xgb::forest_row(0, duration, 4, &dummy, model.params.data(), rows);
  xgb::forest_points(time, duration, 4, &dummy, model.params.data(), points);
  for (int i = 0; i < 4; ++i) {
    if (rows[i] != expected[i] || points[i] != expected[i]) {
      std::fprintf(stderr, "forest cell %d: row %g, point %g, expected %g\n", i, rows[i], points[i],
                   expected[i]);
      return 1;
    }
  }
}
