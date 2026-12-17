// A portfolio whose payments share work in several overlapping ways, with the answers and the
// number of different inputs worked out without the engine.
//
// 120 policies read one of three curves, one of four deductibles and one of three valuation
// bases, and have an amount of their own. 15 states read one of five rates. In state s at
// time t and duration d, policy i is paid
//
//   amount[i] * max(0, price(i, t) * exp(-rate[s] * d) - deductible[i])
//
// with price(i, t) linear between the two ends of its curve.

#ifndef SMKOV_TESTS_SHARED_WORK_H
#define SMKOV_TESTS_SHARED_WORK_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <set>
#include <vector>

namespace shared_work {

constexpr int kPolicies = 120;
constexpr int kStates = 15;
constexpr int kDurations = 19;

struct Portfolio {
  std::vector<double> curve_start;  // the curve at time 0 and at time 1
  std::vector<double> curve_end;
  std::vector<double> deductible;
  std::vector<double> amount;
  std::vector<double> valuation;
  std::vector<double> factor;
  std::vector<double> rate;  // per state
};

// Every pair of curve and deductible has ten policies, and every rate three states.
inline Portfolio overlapping_portfolio() {
  Portfolio p;
  for (int i = 0; i < kPolicies; ++i) {
    const int curve = 1 + i % 3;
    p.curve_start.push_back(2.0 + curve);
    p.curve_end.push_back(3.0 + 2.0 * curve);
    p.deductible.push_back(1.0 + (i / 3) % 4);
    p.valuation.push_back(1.0 + (i / 4) % 3);
    p.amount.push_back(101.0 + i);
    p.factor.push_back(1.0 + (i + 1) / 100.0);
  }
  for (int s = 0; s < kStates; ++s) {
    p.rate.push_back(0.1 * (1 + s % 5));
  }
  return p;
}

// No two policies have the same curve and no two states the same rate.
inline Portfolio distinct_portfolio() {
  Portfolio p = overlapping_portfolio();
  for (int i = 0; i < kPolicies; ++i) {
    p.curve_start[i] = 3.0 + 0.01 * i;
    p.curve_end[i] = 5.0 + 0.02 * i;
  }
  for (int s = 0; s < kStates; ++s) {
    p.rate[s] = 0.1 + 0.03 * s;
  }
  return p;
}

// The curve of the first policy is flat, so that its two columns differ only in later rows.
inline Portfolio flat_first_curve_portfolio() {
  Portfolio p = overlapping_portfolio();
  p.curve_end[0] = p.curve_start[0];
  return p;
}

// 120 copies of one policy.
inline Portfolio identical_portfolio() {
  Portfolio p = overlapping_portfolio();
  for (auto* column :
       {&p.curve_start, &p.curve_end, &p.deductible, &p.amount, &p.valuation, &p.factor}) {
    std::fill(column->begin(), column->end(), column->front());
  }
  return p;
}

inline double price(const Portfolio& p, int i, double t) {
  return (1.0 - t) * p.curve_start[i] + t * p.curve_end[i];
}

inline double payment(const Portfolio& p, int i, int s, double t, double d) {
  const double left = price(p, i, t) * std::exp(-p.rate[s] * d) - p.deductible[i];
  return p.amount[i] * std::max(0.0, left);
}

inline double discount(const Portfolio& p, int i, double t) {
  return std::exp(-0.02 * p.valuation[i] * t) * p.factor[i];
}

// How many different inputs each part of the payments reads at one time, in all policies,
// states and durations. An exact evaluation needs at least this many values.
struct Needed {
  std::size_t prices;
  std::size_t decays;
  std::size_t bases;     // max(0, price * decay - deductible)
  std::size_t payments;  // amount * base
  std::size_t masses;    // one payment per policy, state and duration
  std::size_t discounts;
  std::size_t weights;
};

inline Needed needed(const Portfolio& p, int durations) {
  using Key = std::vector<double>;
  std::set<Key> prices, decays, bases, payments, masses, discounts, weights;
  for (int i = 0; i < kPolicies; ++i) {
    const Key curve{p.curve_start[i], p.curve_end[i]};
    prices.insert(curve);
    discounts.insert({p.valuation[i]});
    weights.insert({p.valuation[i], p.factor[i]});
    for (int s = 0; s < kStates; ++s) {
      for (int k = 0; k < durations; ++k) {
        const auto cell = static_cast<double>(k);
        decays.insert({p.rate[s], cell});
        bases.insert({curve[0], curve[1], p.deductible[i], p.rate[s], cell});
        payments.insert({curve[0], curve[1], p.deductible[i], p.rate[s], cell, p.amount[i]});
        masses.insert({static_cast<double>(i), static_cast<double>(s), cell});
      }
    }
  }
  return {prices.size(), decays.size(),    bases.size(),  payments.size(),
          masses.size(), discounts.size(), weights.size()};
}

}  // namespace shared_work

#endif  // SMKOV_TESTS_SHARED_WORK_H
