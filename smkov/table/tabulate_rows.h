// Evaluate compiled row functions on an individual, time and duration grid.

#ifndef SMKOV_TABLE_DETAIL_TABULATE_ROWS_H
#define SMKOV_TABLE_DETAIL_TABULATE_ROWS_H

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include <smkov/base/error.h>
#include <smkov/base/parallel.h>
#include <smkov/cpu/plugin.h>

namespace smkov {
namespace table {

// Shared maximum element count for host-allocated tabulation buffers.
inline constexpr double kMaxTableCells = 2e9;

// A strided coordinate over (individual b, time step n, duration cell k):
// value(b, n, k) = p[b * sb + n * sn + k * sk]; `len` values at p.
struct TableCoord {
  const double* p = nullptr;
  std::size_t len = 0;
  double sb = 0;
  double sn = 0;
  double sk = 0;
};

namespace detail {
enum class TableRowLayout { Contiguous, Broadcast, Strided, Mapped };

inline void check_coord(const TableCoord& c, int nb, int nn, int nk) {
  if (c.p == nullptr)
    fail("internal: table coordinate without values");
  // The row loops form offsets in double and convert them to ptrdiff_t.
  constexpr double kMaxOffset =
      std::min(0x1p53 - 1.0, static_cast<double>(std::numeric_limits<std::ptrdiff_t>::max()));
  const auto valid_stride = [](double stride) {
    return stride >= 0.0 && stride <= kMaxOffset &&
           static_cast<double>(static_cast<std::ptrdiff_t>(stride)) == stride;
  };
  if (!valid_stride(c.sb) || !valid_stride(c.sn) || !valid_stride(c.sk))
    fail("internal: invalid table stride");
  const double max_offset = (nb - 1) * c.sb + (nn - 1) * c.sn + (nk - 1) * c.sk;
  if (max_offset > kMaxOffset || static_cast<std::size_t>(max_offset) >= c.len)
    fail("internal: table coordinate strides exceed the buffer or supported index range");
}
}  // namespace detail

// Values of a row function fn (with its optional point-list companion pts)
// on the grid nb x nn x nk; an axis the function does not vary over has size
// one. x holds nx data values per individual, par the parameters. The result
// (nb * nn * nk values) is laid out duration fastest, then time, then
// individual. A row of durations is one call, so SIMD row functions work at
// full width. Runs over `threads` OpenMP threads.
//
// With `k_map`, the nk durations are the distinct values of a grid of
// `nk_out` cells (durations clipped at a limit repeat): row r of the result
// holds nk_out values, cell k the value of duration k_map[k] (zero-based),
// each computed once.
inline void tabulate_rows(sm_row_fn fn, sm_points_fn pts, const TableCoord& t, const TableCoord& d,
                          const double* x, std::size_t x_len, int nx, const double* par,
                          std::size_t par_len, int nb, int nn, int nk, int threads, double* out,
                          const int* k_map = nullptr, int nk_out = 0, sm_row_fn x_batch = nullptr) {
  if (fn == nullptr)
    fail("invalid function pointer");
  if (nb < 1 || nn < 1 || nk < 1 || nx < 0)
    fail("internal: invalid table dimensions");
  const double cells = static_cast<double>(nb) * nn * nk;
  if (cells > kMaxTableCells)
    fail("A table of %.0f values is too large; use a smaller `batch_size`.", cells);
  if (x == nullptr || x_len < std::max<std::size_t>(1, static_cast<std::size_t>(nb) * nx)) {
    fail("internal: table covariate block too short");
  }
  if (par == nullptr || par_len < 1)
    fail("internal: table parameter block empty");
  detail::check_coord(t, nb, nn, nk);
  detail::check_coord(d, nb, nn, nk);
  if (t.sk != 0)
    fail("internal: time cannot vary over duration cells");
  if (k_map != nullptr) {
    if (nk_out < 1 || d.sk != 1)
      fail("internal: a duration map needs a row of durations");
    for (int k = 0; k < nk_out; ++k)
      if (k_map[k] < 0 || k_map[k] >= nk)
        fail("internal: invalid duration map");
    const double cells_out = static_cast<double>(nb) * nn * nk_out;
    if (cells_out > kMaxTableCells)
      fail("A table of %.0f values is too large; use a smaller `batch_size`.", cells_out);
  }
  const std::ptrdiff_t rows = static_cast<std::ptrdiff_t>(nb) * nn;
  if (threads < 1)
    threads = 1;
  const int max_useful = cells < 4096.0 ? 1 : std::max(1, static_cast<int>(cells / 4096.0));
  const int team_all = std::max(1, std::min(threads, max_useful));
  if (x_batch != nullptr && nk == 1 && nn == 1 && nb >= 4 && k_map == nullptr) {
    // One value per individual: transpose tiles of up to 64 individuals into L1-resident
    // SoA blocks and evaluate across individuals with full SIMD width. The time and the
    // duration are the two columns after the covariates.
    constexpr int kTile = 64;
    const int n_tiles = (nb + kTile - 1) / kTile;
    const int team = std::max(1, std::min(threads, n_tiles));
    smkov::threading::for_static(team, n_tiles, [&](int, int tbeg, int tend) {
      std::vector<double> x_soa((static_cast<std::size_t>(nx) + 2) * kTile);
      alignas(32) double out_tile[kTile];
      for (int tile = tbeg; tile < tend; ++tile) {
        const int b0 = tile * kTile;
        const int cnt = std::min(kTile, nb - b0);
        const int cnt_pad = (cnt + 3) & ~3;
        for (int c = 0; c < nx + 2; ++c) {
          const double* src = c < nx ? x + c : c == nx ? t.p : d.p;
          const double stride = c < nx ? nx : c == nx ? t.sb : d.sb;
          double* dst = x_soa.data() + static_cast<std::size_t>(c) * kTile;
          for (int i = 0; i < cnt; ++i) {
            dst[i] = src[static_cast<std::size_t>(b0 + i) * static_cast<std::size_t>(stride)];
          }
          const double pad = dst[cnt - 1];
          for (int i = cnt; i < cnt_pad; ++i) {
            dst[i] = pad;
          }
        }
        x_batch(t.p[0], x_soa.data(), cnt_pad, x, par, out_tile);
        std::copy_n(out_tile, cnt, out + b0);
      }
    });
    return;
  }
  if (pts != nullptr && nk == 1 && nn > 1 && k_map == nullptr) {
    // One value per (individual, time step): time and duration both run
    // along the time axis, so a whole individual is one list of points.
    const bool t_run = t.sn == 1;
    const bool d_run = d.sn == 1;
    if ((t_run || t.sn == 0) && (d_run || d.sn == 0)) {
      // for_static() runs a team of one in the calling thread
      const int team = std::min(team_all, nb);
      smkov::threading::for_static(team, nb, [&](int, int b_beg, int b_end) {
        std::vector<double> tb(t_run ? 0 : nn), db(d_run ? 0 : nn);
        for (int b = b_beg; b < b_end; ++b) {
          const double* tp = t.p + static_cast<std::ptrdiff_t>(b * t.sb);
          const double* dp = d.p + static_cast<std::ptrdiff_t>(b * d.sb);
          if (!t_run) {
            std::fill(tb.begin(), tb.end(), tp[0]);
            tp = tb.data();
          }
          if (!d_run) {
            std::fill(db.begin(), db.end(), dp[0]);
            dp = db.data();
          }
          pts(tp, dp, nn, x + static_cast<std::ptrdiff_t>(b) * nx, par,
              out + static_cast<std::ptrdiff_t>(b) * nn);
        }
      });
      return;
    }
  }
  const int team = rows < 8 ? 1 : std::min(team_all, static_cast<int>(rows));
  using Layout = detail::TableRowLayout;
  const auto run_rows = [&](auto row_layout) {
    constexpr auto kLayout = decltype(row_layout)::value;
    const auto duration_stride = static_cast<std::ptrdiff_t>(d.sk);
    // Axis legend: b is the individual, n is the time step, k is the duration cell.
    smkov::threading::for_static(team, rows, [&](int, std::ptrdiff_t begin, std::ptrdiff_t end) {
      std::vector<double> scratch(kLayout == Layout::Mapped || kLayout == Layout::Strided ? nk : 0);
      for (std::ptrdiff_t r = begin; r < end; ++r) {
        const std::ptrdiff_t b = r / nn;
        const std::ptrdiff_t n = r % nn;
        const auto base_t = static_cast<std::ptrdiff_t>(b * t.sb + n * t.sn);
        const auto base_d = static_cast<std::ptrdiff_t>(b * d.sb + n * d.sn);
        const double* duration = d.p + base_d;
        if constexpr (kLayout == Layout::Strided) {
          for (int k = 0; k < nk; ++k)
            scratch[k] = duration[k * duration_stride];
          duration = scratch.data();
        }
        if constexpr (kLayout == Layout::Mapped) {
          fn(t.p[base_t], duration, nk, x + b * nx, par, scratch.data());
          double* row = out + r * nk_out;
          for (int k = 0; k < nk_out; ++k)
            row[k] = scratch[k_map[k]];
        } else if constexpr (kLayout == Layout::Broadcast) {
          double value;
          fn(t.p[base_t], duration, 1, x + b * nx, par, &value);
          std::fill_n(out + r * nk, nk, value);
        } else {
          fn(t.p[base_t], duration, nk, x + b * nx, par, out + r * nk);
        }
      }
    });
  };
  if (k_map != nullptr) {
    run_rows(std::integral_constant<Layout, Layout::Mapped>{});
  } else if (d.sk == 1 || nk == 1) {
    run_rows(std::integral_constant<Layout, Layout::Contiguous>{});
  } else if (d.sk == 0) {
    run_rows(std::integral_constant<Layout, Layout::Broadcast>{});
  } else {
    run_rows(std::integral_constant<Layout, Layout::Strided>{});
  }
}

}  // namespace table
}  // namespace smkov

#endif  // SMKOV_TABLE_DETAIL_TABULATE_ROWS_H
