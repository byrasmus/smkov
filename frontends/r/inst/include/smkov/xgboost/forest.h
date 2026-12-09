#ifndef SMKOV_XGBOOST_H
#define SMKOV_XGBOOST_H

#include <algorithm>
#include <cmath>
#include <limits>

namespace smkov::detail {

inline constexpr double kXgbFloatMax = std::numeric_limits<float>::max();
inline constexpr double kXgbOverflowLimit = kXgbFloatMax + 0x1p103;

// XGBoost compares features and accumulates scores in single precision.
inline float xgb_float(double value) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  if (value >= kXgbOverflowLimit) {
    return kInf;
  }
  if (value <= -kXgbOverflowLimit) {
    return -kInf;
  }
  if (value > kXgbFloatMax) {
    return static_cast<float>(kXgbFloatMax);
  }
  if (value < -kXgbFloatMax) {
    return static_cast<float>(-kXgbFloatMax);
  }
  return static_cast<float>(value);
}

// The smallest double that rounds to `threshold` or above in single precision. A feature is
// below the threshold of a split exactly when its double is below this number.
inline double xgb_double_threshold(float threshold) {
  const float below = std::nextafter(threshold, -std::numeric_limits<float>::infinity());
  const double middle = 0.5 * (static_cast<double>(below) + static_cast<double>(threshold));
  return xgb_float(middle) == threshold
             ? middle
             : std::nextafter(middle, std::numeric_limits<double>::infinity());
}

// Following the same branch at every visited split is sufficient to
// reproduce a score. Intersect those branch ranges in float precision.
template <bool Track>
struct XgbCoordinate {
  static constexpr float kInf = std::numeric_limits<float>::infinity();
  float value;
  float low = -kInf;
  float high = kInf;

  explicit XgbCoordinate(double value) : value(xgb_float(value)) {}

  bool left(float threshold, bool missing_left) {
    if (std::isnan(value))
      return missing_left;
    const bool below = value < threshold;
    if constexpr (Track) {
      if (below)
        high = std::min(high, threshold);
      else
        low = std::max(low, threshold);
    }
    return below;
  }

  bool contains(const XgbCoordinate& other) const {
    if (std::isnan(value))
      return std::isnan(other.value);
    return low <= other.value && (other.value < high || high == kInf);
  }
};

template <class Predict>
void xgb_row(double t, const double* d, int n, double* out, const Predict& predict) {
  XgbCoordinate<false> time(t);
  if (n == 1) {
    XgbCoordinate<false> duration(d[0]);
    out[0] = predict(time, duration);
  } else if (n > 1) {
    XgbCoordinate<true> duration(d[0]);
    double value = out[0] = predict(time, duration);
    for (int k = 1; k < n; ++k) {
      XgbCoordinate<true> next(d[k]);
      if (!duration.contains(next)) {
        duration = next;
        value = predict(time, duration);
      }
      out[k] = value;
    }
  }
}

template <class Predict>
void xgb_points(const double* t, const double* d, int n, double* out, const Predict& predict) {
  if (n <= 0)
    return;
  XgbCoordinate<true> time(t[0]), duration(d[0]);
  double value = out[0] = predict(time, duration);
  for (int k = 1; k < n; ++k) {
    XgbCoordinate<true> next_time(t[k]), next_duration(d[k]);
    if (!time.contains(next_time) || !duration.contains(next_duration)) {
      time = next_time;
      duration = next_duration;
      value = predict(time, duration);
    }
    out[k] = value;
  }
}

}  // namespace smkov::detail
#endif
