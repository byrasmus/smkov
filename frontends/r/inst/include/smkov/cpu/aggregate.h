#ifndef SMKOV_AGGREGATE_H
#define SMKOV_AGGREGATE_H

// Pre-solve linear portfolio aggregation for smkov.
//
// Because the semi-Markov midpoint characteristic scheme and all cashflow views
// are strictly linear in the initial point-mass distribution PI[b, s], any set
// of individuals that share identical covariate inputs and starting durations
// can be collapsed into a single representative super-individual whose initial
// mass is the weighted sum of its members' initial masses:
//
//   PI_agg[g, s] = sum_{b in C_g} w_b * PI[b, s].
//
// Solving only the G <= B representative classes and summing the resulting
// trajectories yields exact portfolio totals with G / B work.

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/model/plan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace smkov {
namespace aggregate {

namespace detail {

inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline std::uint64_t hash_combine(std::uint64_t h, std::uint64_t v) {
  return splitmix64(h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
}

inline std::uint64_t double_bits(double v) {
  // A model function can distinguish signed zeros, for example by taking a reciprocal.
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

}  // namespace detail

struct GroupPlan {
  int n_in = 0;
  int n_groups = 0;
  double total_weight = 0.0;
  std::vector<int> rep;          // length n_groups: representative individual index in [0, n_in)
  std::vector<int> group_of;     // length n_in: group index in [0, n_groups)
  std::vector<int> group_count;  // length n_groups: number of members in group
  std::vector<double> group_weight;  // length n_groups: summed weight in group
  // Per-initial-state aggregated masses and representative durations:
  // agg_mass[s][g], agg_dur[s][g] for s in [0, n_init_states), g in [0, n_groups).
  std::vector<std::vector<double>> agg_mass;
  std::vector<std::vector<double>> agg_dur;
};

struct NumericKey {
  const double* values;
  std::size_t stride;

  double operator[](std::size_t row) const {
    return values[row * stride];
  }
};

// Group B individuals into exact equivalence classes by (num_cols, int_cols,
// varying initial durations) and accumulate weighted initial masses per group.
//
// - num_cols: n_num pointers, each length B.
// - int_cols: n_int pointers, each length B.
// - weights: nullptr (unit weight 1.0), length-1 (broadcast), or length-B;
//            every entry must be finite and >= 0.
// - init_mass[s], init_dur[s]: pointers of length init_mass_len[s], init_dur_len[s]
//            (each 1 or B) for s = 0..n_states-1.
// - positions: optional B zero-based state indices replacing the mass columns.
//              All states then share one initial-duration column.
// Double keys compare bitwise, preserving signed zeros. Any individual with a
// NaN in a numeric key column or duration stays in its own group to preserve
// exact NaN propagation.
template <class NumericColumn>
inline GroupPlan group_keyed_individuals(int B, const NumericColumn* num_cols, int n_num,
                                         const int* const* int_cols, int n_int,
                                         const double* weights, int weights_len,
                                         const double* const* init_mass, const int* init_mass_len,
                                         const double* const* init_dur, const int* init_dur_len,
                                         int n_states, const int* positions = nullptr,
                                         int threads = 1) {
  if (B < 1)
    fail("aggregate: number of individuals must be at least 1");
  if (weights != nullptr && weights_len != 1 && weights_len != B) {
    fail("aggregate: `weights` must have length 1 or one value per individual");
  }
  if (positions != nullptr) {
    plan::validate_initial_indices(positions, static_cast<std::size_t>(B), n_states);
  }
  for (int s = 0; s < n_states; ++s) {
    if (positions == nullptr && init_mass_len[s] != 1 && init_mass_len[s] != B)
      fail("aggregate: invalid initial mass length");
    if (init_dur_len[s] != 1 && init_dur_len[s] != B)
      fail("aggregate: invalid initial duration length");
    if (positions != nullptr &&
        (init_dur[s] != init_dur[0] || init_dur_len[s] != init_dur_len[0])) {
      fail("aggregate: indexed starting states must share one initial-duration column");
    }
  }

  // Only include varying initial durations (length == B) in the equivalence key.
  std::vector<const double*> dur_keys;
  dur_keys.reserve(static_cast<std::size_t>(n_states));
  const int duration_columns = positions == nullptr ? n_states : 1;
  for (int s = 0; s < duration_columns; ++s) {
    if (init_dur_len[s] == B)
      dur_keys.push_back(init_dur[s]);
  }
  const int n_dkey = static_cast<int>(dur_keys.size());

  GroupPlan out;
  out.n_in = B;
  out.group_of.assign(static_cast<std::size_t>(B), 0);

  // Open-addressing hash table storing group index + 1 (0 = empty).
  std::size_t cap = 16;
  while (cap < static_cast<std::size_t>(B) * 2)
    cap <<= 1;
  std::vector<int> table(cap, 0);
  const std::size_t mask = cap - 1;

  auto same_row = [&](int a, int b) -> bool {
    for (int c = 0; c < n_int; ++c) {
      if (int_cols[c][a] != int_cols[c][b])
        return false;
    }
    for (int c = 0; c < n_num; ++c) {
      if (detail::double_bits(num_cols[c][a]) != detail::double_bits(num_cols[c][b]))
        return false;
    }
    for (int c = 0; c < n_dkey; ++c) {
      if (detail::double_bits(dur_keys[c][a]) != detail::double_bits(dur_keys[c][b]))
        return false;
    }
    return true;
  };

  out.rep.reserve(static_cast<std::size_t>(B));
  out.group_count.reserve(static_cast<std::size_t>(B));
  out.group_weight.reserve(static_cast<std::size_t>(B));

  std::vector<std::uint64_t> hashes;
  std::vector<unsigned char> nan_flags;
  const bool parallel_hash = (threads > 1 && B >= 8192);
  if (parallel_hash) {
    hashes.resize(static_cast<std::size_t>(B));
    nan_flags.resize(static_cast<std::size_t>(B), 0);
    std::atomic<bool> bad_weight{false};
    const int hteam = std::min(threads, std::max(1, B / 2048));
    threading::for_static(hteam, B, [&](int, int beg, int end) {
      for (int b = beg; b < end; ++b) {
        const double wb = weights == nullptr ? 1.0 : (weights_len == 1 ? weights[0] : weights[b]);
        if (!std::isfinite(wb) || wb < 0.0) {
          bad_weight.store(true, std::memory_order_relaxed);
          continue;
        }
        bool has_nan = false;
        std::uint64_t h = 0x517cc1b727220a95ULL;
        for (int c = 0; c < n_int; ++c) {
          h = detail::hash_combine(
              h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(int_cols[c][b])));
        }
        for (int c = 0; c < n_num; ++c) {
          const double v = num_cols[c][b];
          if (std::isnan(v)) {
            has_nan = true;
            break;
          }
          h = detail::hash_combine(h, detail::double_bits(v));
        }
        if (!has_nan) {
          for (int c = 0; c < n_dkey; ++c) {
            const double v = dur_keys[c][b];
            if (std::isnan(v)) {
              has_nan = true;
              break;
            }
            h = detail::hash_combine(h, detail::double_bits(v));
          }
        }
        hashes[static_cast<std::size_t>(b)] = h;
        nan_flags[static_cast<std::size_t>(b)] = has_nan ? 1 : 0;
      }
    });
    if (bad_weight.load(std::memory_order_relaxed)) {
      fail("aggregate: `weights` must contain finite non-negative numbers");
    }
  }

  double total_w = 0.0;
  for (int b = 0; b < B; ++b) {
    const double wb = weights == nullptr ? 1.0 : (weights_len == 1 ? weights[0] : weights[b]);
    if (!parallel_hash && (!std::isfinite(wb) || wb < 0.0)) {
      fail("aggregate: `weights` must contain finite non-negative numbers");
    }
    total_w += wb;

    bool has_nan = false;
    std::uint64_t h = 0;
    if (parallel_hash) {
      h = hashes[static_cast<std::size_t>(b)];
      has_nan = nan_flags[static_cast<std::size_t>(b)] != 0;
    } else {
      h = 0x517cc1b727220a95ULL;
      for (int c = 0; c < n_int; ++c) {
        h = detail::hash_combine(
            h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(int_cols[c][b])));
      }
      for (int c = 0; c < n_num; ++c) {
        const double v = num_cols[c][b];
        if (std::isnan(v)) {
          has_nan = true;
          break;
        }
        h = detail::hash_combine(h, detail::double_bits(v));
      }
      if (!has_nan) {
        for (int c = 0; c < n_dkey; ++c) {
          const double v = dur_keys[c][b];
          if (std::isnan(v)) {
            has_nan = true;
            break;
          }
          h = detail::hash_combine(h, detail::double_bits(v));
        }
      }
    }

    int g = -1;
    if (!has_nan) {
      std::size_t slot = static_cast<std::size_t>(h) & mask;
      while (true) {
        const int entry = table[slot];
        if (entry == 0) {
          g = out.n_groups++;
          table[slot] = g + 1;
          out.rep.push_back(b);
          out.group_count.push_back(1);
          out.group_weight.push_back(wb);
          break;
        }
        const int cand = entry - 1;
        if (same_row(out.rep[cand], b)) {
          g = cand;
          out.group_count[g] += 1;
          out.group_weight[g] += wb;
          break;
        }
        slot = (slot + 1) & mask;
      }
    } else {
      g = out.n_groups++;
      out.rep.push_back(b);
      out.group_count.push_back(1);
      out.group_weight.push_back(wb);
    }
    out.group_of[b] = g;
  }

  out.total_weight = total_w;
  const int G = out.n_groups;
  out.agg_mass.resize(static_cast<std::size_t>(n_states));
  out.agg_dur.resize(static_cast<std::size_t>(n_states));
  const int steam =
      (threads > 1 && positions == nullptr && n_states >= 2 && B >= 4096)
          ? std::min(threads, n_states)
          : 1;
  const int gteam = (steam == 1) ? threading::memory_team(threads, static_cast<std::size_t>(G)) : 1;
  threading::for_static(steam, n_states, [&](int, int s_beg, int s_end) {
    for (int s = s_beg; s < s_end; ++s) {
      out.agg_mass[s].assign(static_cast<std::size_t>(G), 0.0);
      if (positions == nullptr) {
        if (init_mass_len[s] == 1) {
          const double m0 = init_mass[s][0];
          threading::for_static(gteam, G, [&](int, int g_beg, int g_end) {
            for (int g = g_beg; g < g_end; ++g)
              out.agg_mass[s][g] = m0 * out.group_weight[g];
          });
        } else {
          for (int b = 0; b < B; ++b) {
            const double wb =
                weights == nullptr ? 1.0 : (weights_len == 1 ? weights[0] : weights[b]);
            out.agg_mass[s][out.group_of[b]] += wb * init_mass[s][b];
          }
        }
      }
      if (init_dur_len[s] == 1) {
        out.agg_dur[s].assign(1, init_dur[s][0]);
      } else {
        out.agg_dur[s].resize(static_cast<std::size_t>(G));
        threading::for_static(gteam, G, [&](int, int g_beg, int g_end) {
          for (int g = g_beg; g < g_end; ++g)
            out.agg_dur[s][g] = init_dur[s][out.rep[g]];
        });
      }
    }
  });
  if (positions != nullptr) {
    for (int b = 0; b < B; ++b) {
      const double weight = weights == nullptr ? 1.0 : weights[weights_len == 1 ? 0 : b];
      out.agg_mass[positions[b]][out.group_of[b]] += weight;
    }
  }
  return out;
}

inline GroupPlan group_individuals(int B, const double* const* num_cols, int n_num,
                                   const int* const* int_cols, int n_int, const double* weights,
                                   int weights_len, const double* const* init_mass,
                                   const int* init_mass_len, const double* const* init_dur,
                                   const int* init_dur_len, int n_states,
                                   const int* positions = nullptr) {
  return group_keyed_individuals(B, num_cols, n_num, int_cols, n_int, weights, weights_len,
                                 init_mass, init_mass_len, init_dur, init_dur_len, n_states,
                                 positions);
}

// Sum a column-major array of shape [d0, B, d_rest] along axis 1 (individuals)
// into an output array of shape [d0, 1, d_rest].
inline void sum_individuals_cm(const double* in, std::size_t d0, std::size_t B, std::size_t d_rest,
                               double* out) {
  const std::size_t total = d0 * B * d_rest;
  const int max_t = std::max(1, smkov::threading::max_threads());
  auto reduce_slice = [&](std::size_t k) {
    double* dst = out + k * d0;
    const double* src_base = in + k * (d0 * B);
    std::fill_n(dst, d0, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      const double* col = src_base + b * d0;
      for (std::size_t i = 0; i < d0; ++i)
        dst[i] += col[i];
    }
  };
  if (max_t > 1 && total >= 65536u && d_rest >= 2u) {
    const int team = std::min(max_t, static_cast<int>(d_rest));
    smkov::threading::for_static(team, d_rest, [&](int, std::size_t kb, std::size_t ke) {
      for (std::size_t k = kb; k < ke; ++k)
        reduce_slice(k);
    });
    return;
  }
  if (max_t > 1 && total >= 65536u && d_rest == 1u && B >= 4096u) {
    const int team = std::min(max_t, static_cast<int>(B / 1024u));
    std::vector<double> partials(static_cast<std::size_t>(team) * d0, 0.0);
    smkov::threading::for_static(team, B, [&](int tid, std::size_t bb, std::size_t be) {
      double* p = partials.data() + static_cast<std::size_t>(tid) * d0;
      for (std::size_t b = bb; b < be; ++b) {
        const double* col = in + b * d0;
        for (std::size_t i = 0; i < d0; ++i)
          p[i] += col[i];
      }
    });
    std::fill_n(out, d0, 0.0);
    for (int t = 0; t < team; ++t) {
      const double* p = partials.data() + static_cast<std::size_t>(t) * d0;
      for (std::size_t i = 0; i < d0; ++i)
        out[i] += p[i];
    }
    return;
  }
  for (std::size_t k = 0; k < d_rest; ++k)
    reduce_slice(k);
}

// Weighted and/or NA-ignoring reduction along axis 1 (individuals) of a
// column-major array of shape [d0, B, d_rest] into [d0, 1, d_rest]. Passing
// d0 = 1, d_rest = 1 reduces a length-B 1D vector into out[0].
// When `weights` is non-null, `weights_len` must be 1 (scalar weight) or B.
// When `na_as_zero` is true, NaN values are treated as 0 without copying `in`.
inline void sum_individuals_weighted_cm(const double* in, std::size_t d0, std::size_t B,
                                        std::size_t d_rest, const double* weights,
                                        std::size_t weights_len, bool na_as_zero, double* out) {
  if (weights != nullptr && weights_len != 1 && weights_len != B) {
    fail("internal: weights length must be 1 or individual count");
  }
  if (weights == nullptr && !na_as_zero) {
    sum_individuals_cm(in, d0, B, d_rest, out);
    return;
  }
  const bool scalar_w = weights != nullptr && weights_len == 1;
  const double w0 = scalar_w ? weights[0] : 1.0;
  auto reduce_slice = [&](std::size_t k) {
    double* dst = out + k * d0;
    const double* src_base = in + k * (d0 * B);
    std::fill_n(dst, d0, 0.0);
    if (weights == nullptr) {
      for (std::size_t b = 0; b < B; ++b) {
        const double* col = src_base + b * d0;
        for (std::size_t i = 0; i < d0; ++i) {
          const double v = col[i];
          if (!std::isnan(v))
            dst[i] += v;
        }
      }
    } else if (scalar_w) {
      for (std::size_t b = 0; b < B; ++b) {
        const double* col = src_base + b * d0;
        for (std::size_t i = 0; i < d0; ++i) {
          const double v = col[i];
          if (!na_as_zero || !std::isnan(v))
            dst[i] += v;
        }
      }
      for (std::size_t i = 0; i < d0; ++i)
        dst[i] *= w0;
    } else {
      for (std::size_t b = 0; b < B; ++b) {
        const double wb = weights[b];
        const double* col = src_base + b * d0;
        for (std::size_t i = 0; i < d0; ++i) {
          const double v = col[i];
          if (!na_as_zero || !std::isnan(v))
            dst[i] += v * wb;
        }
      }
    }
  };
  const std::size_t total = d0 * B * d_rest;
  const int max_t = std::max(1, smkov::threading::max_threads());
  if (max_t > 1 && total >= 65536u && d_rest >= 2u) {
    const int team = std::min(max_t, static_cast<int>(d_rest));
    smkov::threading::for_static(team, d_rest, [&](int, std::size_t kb, std::size_t ke) {
      for (std::size_t k = kb; k < ke; ++k)
        reduce_slice(k);
    });
    return;
  }
  for (std::size_t k = 0; k < d_rest; ++k)
    reduce_slice(k);
}

// Concatenate `n_parts` column-major arrays of shape [d0, part_B[p], d_rest]
// along axis 1 (individuals) into `out` of shape [d0, sum(part_B), d_rest].
// The output is split into equal ranges over up to `threads` workers when it
// is large; each copies the parts' contiguous blocks that fall in its range,
// so the page faults of a freshly allocated `out` are taken in parallel.
inline void concat_individuals_cm(const double* const* parts, const std::size_t* part_B,
                                  std::size_t n_parts, std::size_t d0, std::size_t d_rest,
                                  double* out, int threads = 1) {
  std::size_t total_B = 0;
  for (std::size_t p = 0; p < n_parts; ++p)
    total_B += part_B[p];
  if (d0 == 0 || d_rest == 0 || total_B == 0)
    return;
  // One slab per trailing index k: the blocks of every part for that k.
  const std::size_t slab = d0 * total_B;
  const std::size_t total = slab * d_rest;
  const auto copy_range = [&](std::size_t begin, std::size_t end) {
    for (std::size_t k = begin / slab; k < d_rest && k * slab < end; ++k) {
      std::size_t at = k * slab;
      for (std::size_t p = 0; p < n_parts && at < end; ++p) {
        const std::size_t block = d0 * part_B[p];
        const std::size_t lo = std::max(at, begin);
        const std::size_t hi = std::min(at + block, end);
        if (hi > lo) {
          std::memcpy(out + lo, parts[p] + k * block + (lo - at), (hi - lo) * sizeof(double));
        }
        at += block;
      }
    }
  };
  const int team = threading::memory_team(threads, total);
  threading::for_static(team, total,
                        [&](int, std::size_t begin, std::size_t end) { copy_range(begin, end); });
}

}  // namespace aggregate
}  // namespace smkov

#endif
