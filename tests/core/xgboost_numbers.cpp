// XGBoost compares features in single precision. The double threshold decides alike.
#include <smkov/xgboost/forest.h>
#include <smkov/xgboost/json.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

using smkov::detail::xgb_double_threshold;
using smkov::detail::xgb_float;

constexpr double kInf = std::numeric_limits<double>::infinity();

void check(float threshold, double value) {
  const bool expected = xgb_float(value) < threshold;
  if ((value < xgb_double_threshold(threshold)) != expected) {
    std::printf("threshold %a, value %a\n", static_cast<double>(threshold), value);
    throw std::runtime_error("the double threshold sends a value to another branch");
  }
}

// The numbers around the threshold, where rounding to single precision decides.
void check_near(float threshold) {
  const double at = static_cast<double>(threshold);
  const double below =
      static_cast<double>(std::nextafter(threshold, -std::numeric_limits<float>::infinity()));
  for (double centre : {at, below, 0.5 * (at + below)}) {
    double low = centre;
    double high = centre;
    for (int i = 0; i < 4; ++i) {
      check(threshold, low);
      check(threshold, high);
      low = std::nextafter(low, -kInf);
      high = std::nextafter(high, kInf);
    }
  }
  for (double value : {0.0, -0.0, 1.0, -1.0, 1e300, -1e300, kInf, -kInf}) {
    check(threshold, value);
  }
}

void check_rejected_json() {
  for (const char* json : {"[\"short\\u0\"]", "{\"learner\":{},\"learner\":{}}", "{\"a\":[1,]}"}) {
    try {
      smkov::xgboost::read_saved_json(json);
    } catch (const smkov::error&) {
      continue;
    }
    throw std::runtime_error("accepted a malformed XGBoost JSON document");
  }
}

}  // namespace

int main() {
  check_rejected_json();
  using limits = std::numeric_limits<float>;
  for (float threshold : {0.0F, -0.0F, 1.0F, -1.0F, 65.0F, 0.1F, limits::min(), -limits::min(),
                          limits::denorm_min(), -limits::denorm_min()}) {
    check_near(threshold);
  }
  std::mt19937 random(7);
  for (int i = 0; i < 200000; ++i) {
    const std::uint32_t bits = random();
    float threshold;
    std::memcpy(&threshold, &bits, sizeof(threshold));
    if (std::isfinite(threshold) && std::fabs(threshold) < limits::max()) {
      check_near(threshold);
    }
  }
  std::puts("Checked the double thresholds of 200000 splits.");
  return 0;
}
