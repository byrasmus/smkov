// Generate one OpenCL kernel for the selected launch mode.

#ifndef SMKOV_GPU_KERNEL_SOURCE_H
#define SMKOV_GPU_KERNEL_SOURCE_H

#include <smkov/gpu/kernel_pack.h>

#include <cstdio>

namespace smkov {
namespace gpu {
namespace detail {

inline void emit_view_term(std::ostream& out, const char* accumulator, const char* prefix,
                           int attachment, bool has_coeff, std::size_t coeff_table_idx) {
  if (!has_coeff) {
    out << " " << accumulator << " += " << prefix << attachment << ";";
  } else {
    out << " " << accumulator << " += tables[" << coeff_table_idx << "UL] * " << prefix
        << attachment << ";";
  }
}

inline void emit_neumaier_add(std::ostream& out, const char* indent, const char* sum,
                              const char* correction, const char* value, const char* next,
                              bool finish = false) {
  const char* separator = finish ? " " : "\n";
  out << indent << (finish ? "{ " : "") << "const sm_real " << next << " = " << sum << " + "
      << value << ";" << separator;
  if (!finish)
    out << indent;
  out << correction << " += (fabs(" << sum << ") >= fabs(" << value << ")) ? ((" << sum << " - "
      << next << ") + " << value << ") : ((" << value << " - " << next << ") + " << sum << ");"
      << separator;
  if (!finish)
    out << indent;
  out << sum << " = " << next;
  if (finish)
    out << " + " << correction << "; }\n";
  else
    out << ";\n";
}

// Pack all tables and generate the selected OpenCL C kernel (1D SoA, 2D
// Cooperative, or Cohort-Parallel) in strict FP64 or opt-in FP32. Generating
// only the selected entry point minimizes driver JIT compilation time.
inline GeneratedKernel generate_opencl_kernel(const smkov::Solver& s, LaunchMode requested_mode,
                                              Precision prec, const KernelFactorData& tables,
                                              std::size_t local_mem_bytes = 65536u,
                                              std::size_t min_local_sz = 32u) {
  GeneratedKernel gk;
  gk.precision = prec;
  gk.row_groups = static_cast<int>(tables.ir_groups.size());

  // Pack tables and IR functions in deterministic model-traversal order (never
  // pointer-address order) so repeated solves reuse the compiled GPU binary cache.
  for (std::size_t fi = 0; fi < tables.ir_functions.size(); ++fi) {
    gk.packed.fn_id.emplace(tables.ir_functions[fi].key, static_cast<int>(fi));
  }
  // Identify B-varying strided tables (sb > 1) and multi-column IR covariates
  // (nx > 1) eligible for b-major SoA transposition (coalesced warp loads).
  // Skip original packing for pointers whose only uses are transposed so H2D
  // volume never doubles.
  gk.packed.soa_B = s.B;
  std::map<const double*, int> non_soa_uses;
  std::vector<SoaTableKey> soa_tab_list;
  std::map<SoaTableKey, int> soa_tab_seen;
  std::vector<std::pair<const double*, int>> soa_x_list;
  std::map<std::pair<const double*, int>, int> soa_x_seen;
  if (s.B >= 32) {
    const std::size_t B_sz = static_cast<std::size_t>(s.B);
    detail::visit_model_expressions(s, [&](const smkov::engine::Expr& ex) {
      for (const auto& term : ex.terms) {
        for (const auto& f : term) {
          if (f.fn != nullptr) {
            if (f.t.p != nullptr)
              ++non_soa_uses[f.t.p];
            if (f.d.p != nullptr)
              ++non_soa_uses[f.d.p];
            if (f.par != nullptr)
              ++non_soa_uses[f.par];
            if (!detail::is_xgboost_forest_fn(f.fn) && !detail::is_interp_table_fn(f.fn) &&
                f.nx > 1 && f.x != nullptr && B_sz * static_cast<std::size_t>(f.nx) <= (2u << 20)) {
              const std::pair<const double*, int> xkey{f.x, f.nx};
              if (soa_x_seen.emplace(xkey, 1).second)
                soa_x_list.push_back(xkey);
            } else if (f.x != nullptr) {
              ++non_soa_uses[f.x];
            }
          } else if (f.p != nullptr) {
            const std::size_t n_dim = (f.sn != 0) ? static_cast<std::size_t>(s.N) : 1u;
            const std::size_t k_dim = (f.sk != 0) ? static_cast<std::size_t>(s.Wt) : 1u;
            const std::size_t total = B_sz * n_dim * k_dim;
            if (f.sb > 1 && total <= (32u << 20)) {
              const SoaTableKey skey{f.p, f.sb, f.sn, f.sk};
              if (soa_tab_seen.emplace(skey, 1).second)
                soa_tab_list.push_back(skey);
            } else {
              ++non_soa_uses[f.p];
            }
          }
        }
      }
      return true;
    });
    for (const auto& grp : tables.ir_groups) {
      if (grp.t.p != nullptr)
        ++non_soa_uses[grp.t.p];
      if (grp.d.p != nullptr)
        ++non_soa_uses[grp.d.p];
      if (grp.par != nullptr)
        ++non_soa_uses[grp.par];
      if (grp.nx > 1 && grp.x != nullptr && B_sz * static_cast<std::size_t>(grp.nx) <= (2u << 20)) {
        const std::pair<const double*, int> xkey{grp.x, grp.nx};
        if (soa_x_seen.emplace(xkey, 1).second)
          soa_x_list.push_back(xkey);
      } else if (grp.x != nullptr) {
        ++non_soa_uses[grp.x];
      }
    }
  }

  // Compute deterministic layout offsets up front so the destination table
  // buffer is allocated exactly once (directly as float in Float32 mode,
  // avoiding a full double copy + downcast pass) and SoA transposes are cache-tiled.
  std::size_t cursor = 0;
  gk.packed.view_coeffs_offset = cursor;
  cursor += s.view_coeffs.size();
  std::vector<std::pair<const double*, std::size_t>> plain_copies;
  plain_copies.reserve(tables.order.size());
  for (const double* ptr : tables.order) {
    if (s.B >= 32 && non_soa_uses.find(ptr) == non_soa_uses.end() &&
        (!soa_tab_list.empty() || !soa_x_list.empty())) {
      continue;  // All references to `ptr` use its b-major SoA copy below.
    }
    const std::size_t ext = tables.extents.at(ptr);
    gk.packed.table_offset.emplace(ptr, cursor);
    plain_copies.emplace_back(ptr, ext);
    cursor += ext;
  }
  const std::size_t B_sz = static_cast<std::size_t>(s.B);
  if (s.B >= 32) {
    for (const auto& xkey : soa_x_list) {
      gk.packed.soa_ir_x.emplace(xkey, cursor);
      cursor += B_sz * static_cast<std::size_t>(xkey.second);
    }
    for (const auto& skey : soa_tab_list) {
      const std::size_t n_dim = (skey.sn != 0) ? static_cast<std::size_t>(s.N) : 1u;
      const std::size_t k_dim = (skey.sk != 0) ? static_cast<std::size_t>(s.Wt) : 1u;
      const std::size_t sn_soa = (skey.sn != 0) ? B_sz : 0u;
      const std::size_t sk_soa = (skey.sk != 0) ? (B_sz * n_dim) : 0u;
      gk.packed.soa_tables.emplace(skey, SoaTableEntry{cursor, sn_soa, sk_soa});
      cursor += B_sz * n_dim * k_dim;
    }
  }
  const std::size_t total_table_elems = std::max<std::size_t>(1u, cursor);

  auto pack_all_tables = [&](auto* dst_base) {
    using ElemT = typename std::remove_pointer<decltype(dst_base)>::type;
    if (cursor == 0) {
      dst_base[0] = static_cast<ElemT>(0.0);
      return;
    }
    for (std::size_t i = 0; i < s.view_coeffs.size(); ++i)
      dst_base[gk.packed.view_coeffs_offset + i] = static_cast<ElemT>(s.view_coeffs[i]);
    const int team = std::max(1, std::min(smkov::threading::max_threads(), 8));
    for (const auto& pc : plain_copies) {
      const double* src = pc.first;
      const std::size_t ext = pc.second;
      ElemT* dst = dst_base + gk.packed.table_offset.at(src);
      if (ext >= 65536u && team > 1) {
        smkov::threading::for_static(team, ext, [&](int, std::size_t i0, std::size_t i1) {
          for (std::size_t i = i0; i < i1; ++i)
            dst[i] = static_cast<ElemT>(src[i]);
        });
      } else {
        for (std::size_t i = 0; i < ext; ++i)
          dst[i] = static_cast<ElemT>(src[i]);
      }
    }
    if (s.B >= 32) {
      for (const auto& xkey : soa_x_list) {
        const std::size_t nx_sz = static_cast<std::size_t>(xkey.second);
        ElemT* dst = dst_base + gk.packed.soa_ir_x.at(xkey);
        const double* src_all = xkey.first;
        smkov::threading::for_static(team, B_sz, [&](int, std::size_t b0, std::size_t b1) {
          for (std::size_t b = b0; b < b1; ++b) {
            const double* src = src_all + b * nx_sz;
            for (std::size_t col = 0; col < nx_sz; ++col)
              dst[col * B_sz + b] = static_cast<ElemT>(src[col]);
          }
        });
      }
      for (const auto& skey : soa_tab_list) {
        const std::size_t n_dim = (skey.sn != 0) ? static_cast<std::size_t>(s.N) : 1u;
        const std::size_t k_dim = (skey.sk != 0) ? static_cast<std::size_t>(s.Wt) : 1u;
        const auto& ent = gk.packed.soa_tables.at(skey);
        ElemT* dst = dst_base + ent.off;
        const double* src_all = skey.ptr;
        const std::size_t sb_sz = static_cast<std::size_t>(skey.sb);
        const std::size_t sn_sz = static_cast<std::size_t>(skey.sn);
        const std::size_t sk_sz = static_cast<std::size_t>(skey.sk);
        constexpr std::size_t kTile = 16u;
        smkov::threading::for_static(team, B_sz, [&](int, std::size_t b0, std::size_t b1) {
          if (skey.sn == 1 && k_dim == 1u) {
            // Common (b, n) table: 16x16 cache-tiled transpose so both reads and writes hit L1.
            for (std::size_t bt = b0; bt < b1; bt += kTile) {
              const std::size_t bend = std::min(bt + kTile, b1);
              for (std::size_t nt = 0; nt < n_dim; nt += kTile) {
                const std::size_t nend = std::min(nt + kTile, n_dim);
                for (std::size_t b = bt; b < bend; ++b) {
                  const double* src_row = src_all + b * sb_sz;
                  for (std::size_t n = nt; n < nend; ++n)
                    dst[n * ent.sn + b] = static_cast<ElemT>(src_row[n]);
                }
              }
            }
          } else if (skey.sk == 1 && n_dim == 1u) {
            // Common (b, k) table: 16x16 cache-tiled transpose.
            for (std::size_t bt = b0; bt < b1; bt += kTile) {
              const std::size_t bend = std::min(bt + kTile, b1);
              for (std::size_t kt = 0; kt < k_dim; kt += kTile) {
                const std::size_t kend = std::min(kt + kTile, k_dim);
                for (std::size_t b = bt; b < bend; ++b) {
                  const double* src_row = src_all + b * sb_sz;
                  for (std::size_t k = kt; k < kend; ++k)
                    dst[k * ent.sk + b] = static_cast<ElemT>(src_row[k]);
                }
              }
            }
          } else {
            for (std::size_t k = 0; k < k_dim; ++k) {
              for (std::size_t n = 0; n < n_dim; ++n) {
                const std::size_t dst_nk = n * ent.sn + k * ent.sk;
                const std::size_t src_nk = n * sn_sz + k * sk_sz;
                for (std::size_t b = b0; b < b1; ++b)
                  dst[dst_nk + b] = static_cast<ElemT>(src_all[b * sb_sz + src_nk]);
              }
            }
          }
        });
      }
    }
  };
  if (prec == Precision::Float32) {
    gk.packed.tables_f32.resize(total_table_elems);
    pack_all_tables(gk.packed.tables_f32.data());
  } else {
    gk.packed.tables.resize(total_table_elems);
    pack_all_tables(gk.packed.tables.data());
  }

  gk.packed.ev_offset.assign(s.tasks.size(), 0);
  gk.packed.dur_cell_offset.assign(s.tasks.size(), 0);
  gk.packed.dur_trig_offset.assign(s.tasks.size(), 0);
  for (std::size_t ti = 0; ti < s.tasks.size(); ++ti) {
    const auto& tk = s.tasks[ti];
    if (tk.kind == smkov::engine::SCHEDULED) {
      gk.packed.ev_offset[ti] = gk.packed.ints.size();
      gk.packed.ints.insert(gk.packed.ints.end(), tk.ev_idx.begin(), tk.ev_idx.end());
    } else if (tk.kind == smkov::engine::DURATION) {
      gk.packed.dur_cell_offset[ti] = gk.packed.ints.size();
      gk.packed.ints.insert(gk.packed.ints.end(), tk.dur_cell.begin(), tk.dur_cell.end());
      gk.packed.dur_trig_offset[ti] = gk.packed.ints.size();
      gk.packed.ints.insert(gk.packed.ints.end(), tk.dur_trig.begin(), tk.dur_trig.end());
    }
  }
  if (s.has_stop_step) {
    gk.packed.has_stop_step = true;
    gk.packed.stop_step_offset = gk.packed.ints.size();
    gk.packed.ints.insert(gk.packed.ints.end(), s.stop_step.begin(), s.stop_step.end());
  }
  for (const auto& xp : tables.xgb_pars) {
    const std::size_t plen = tables.xgb_par_lens.at(xp.first);
    const std::size_t off = detail::pack_xgboost_forest_ints(xp.first, plen, gk.packed.ints);
    gk.packed.xgb_par_int_offset.emplace(xp.first, off);
  }
  for (const auto& xx : tables.xgb_xs) {
    const int nx = tables.xgb_x_nxs.at(xx.first);
    const std::size_t off = gk.packed.ints.size();
    gk.packed.xgb_x_int_offset.emplace(xx.first, off);
    gk.packed.ints.push_back(s.B);
    if (nx > 0 && xx.first != nullptr) {
      const std::size_t start = gk.packed.ints.size();
      gk.packed.ints.resize(start + static_cast<std::size_t>(nx) * static_cast<std::size_t>(s.B));
      for (int b = 0; b < s.B; ++b) {
        const double* src = xx.first + static_cast<std::size_t>(b) * static_cast<std::size_t>(nx);
        for (int j = 0; j < nx; ++j) {
          gk.packed.ints[start + static_cast<std::size_t>(j) * static_cast<std::size_t>(s.B) + b] =
              static_cast<int>(src[j]);
        }
      }
    }
  }
  if (gk.packed.ints.empty())
    gk.packed.ints.push_back(0);

  // Assign deterministic meta[] slots for all packed buffer offsets and strides
  // so generated OpenCL C source stays invariant across B, N, Wt, Kr changes.
  auto push_meta = [&](std::size_t val) -> std::size_t {
    const std::size_t idx = gk.packed.meta.size();
    gk.packed.meta.push_back(static_cast<std::uint64_t>(val));
    return idx;
  };
  auto ensure_table_meta = [&](const double* ptr) {
    if (gk.packed.table_meta_id.find(ptr) == gk.packed.table_meta_id.end()) {
      gk.packed.table_meta_id.emplace(ptr, push_meta(gk.packed.table_offset.at(ptr)));
    }
  };
  auto register_coord_meta = [&](const smkov::engine::Coord& c) {
    if (c.p == nullptr)
      return;
    const SoaTableKey key{c.p, c.sb, c.sn, c.sk};
    if (gk.packed.factor_meta_id.find(key) != gk.packed.factor_meta_id.end())
      return;
    const std::size_t id = push_meta(gk.packed.table_offset.at(c.p));
    push_meta(static_cast<std::size_t>(c.sb));
    push_meta(static_cast<std::size_t>(c.sn));
    push_meta(static_cast<std::size_t>(c.sk));
    gk.packed.factor_meta_id.emplace(key, id);
  };
  detail::visit_model_expressions(s, [&](const smkov::engine::Expr& ex) {
    for (const auto& term : ex.terms) {
      for (const auto& f : term) {
        if (f.fn != nullptr) {
          register_coord_meta(f.t);
          register_coord_meta(f.d);
          if (detail::is_xgboost_forest_fn(f.fn)) {
            if (gk.packed.xgb_par_meta_id.find(f.par) == gk.packed.xgb_par_meta_id.end()) {
              gk.packed.xgb_par_meta_id.emplace(f.par,
                                                push_meta(gk.packed.xgb_par_int_offset.at(f.par)));
            }
            if (gk.packed.xgb_x_meta_id.find(f.x) == gk.packed.xgb_x_meta_id.end()) {
              gk.packed.xgb_x_meta_id.emplace(f.x, push_meta(gk.packed.xgb_x_int_offset.at(f.x)));
            }
          } else if (detail::is_interp_table_fn(f.fn)) {
            ensure_table_meta(f.par);
            ensure_table_meta(f.x);
          } else {
            ensure_table_meta(f.par);
            const std::pair<const double*, int> xkey{f.x, f.nx};
            if (gk.packed.ir_x_meta_id.find(xkey) == gk.packed.ir_x_meta_id.end()) {
              auto xsoa = gk.packed.soa_ir_x.find(xkey);
              if (xsoa != gk.packed.soa_ir_x.end()) {
                const std::size_t id = push_meta(xsoa->second);
                push_meta(1u);
                push_meta(static_cast<std::size_t>(gk.packed.soa_B));
                gk.packed.ir_x_meta_id.emplace(xkey, id);
              } else {
                const std::size_t id = push_meta(gk.packed.table_offset.at(f.x));
                push_meta(static_cast<std::size_t>(f.nx));
                push_meta(1u);
                gk.packed.ir_x_meta_id.emplace(xkey, id);
              }
            }
          }
        } else if (f.p != nullptr) {
          const SoaTableKey key{f.p, f.sb, f.sn, f.sk};
          if (gk.packed.factor_meta_id.find(key) == gk.packed.factor_meta_id.end()) {
            auto sit = gk.packed.soa_tables.find(key);
            if (sit != gk.packed.soa_tables.end()) {
              const std::size_t id = push_meta(sit->second.off);
              push_meta(1u);
              push_meta(sit->second.sn);
              push_meta(sit->second.sk);
              gk.packed.factor_meta_id.emplace(key, id);
            } else {
              const std::size_t id = push_meta(gk.packed.table_offset.at(f.p));
              push_meta(static_cast<std::size_t>(f.sb));
              push_meta(static_cast<std::size_t>(f.sn));
              push_meta(static_cast<std::size_t>(f.sk));
              gk.packed.factor_meta_id.emplace(key, id);
            }
          }
        }
      }
    }
    return true;
  });
  for (const auto& grp : tables.ir_groups) {
    register_coord_meta(grp.t);
    register_coord_meta(grp.d);
    ensure_table_meta(grp.par);
    const std::pair<const double*, int> xkey{grp.x, grp.nx};
    if (gk.packed.ir_x_meta_id.find(xkey) == gk.packed.ir_x_meta_id.end()) {
      auto xsoa = gk.packed.soa_ir_x.find(xkey);
      if (xsoa != gk.packed.soa_ir_x.end()) {
        const std::size_t id = push_meta(xsoa->second);
        push_meta(1u);
        push_meta(static_cast<std::size_t>(gk.packed.soa_B));
        gk.packed.ir_x_meta_id.emplace(xkey, id);
      } else {
        const std::size_t id = push_meta(gk.packed.table_offset.at(grp.x));
        push_meta(static_cast<std::size_t>(grp.nx));
        push_meta(1u);
        gk.packed.ir_x_meta_id.emplace(xkey, id);
      }
    }
  }
  gk.packed.ev_meta_id.assign(s.tasks.size(), 0);
  gk.packed.dur_cell_meta_id.assign(s.tasks.size(), 0);
  gk.packed.dur_trig_meta_id.assign(s.tasks.size(), 0);
  for (std::size_t ti = 0; ti < s.tasks.size(); ++ti) {
    const auto& tk = s.tasks[ti];
    if (tk.kind == smkov::engine::SCHEDULED) {
      gk.packed.ev_meta_id[ti] = push_meta(gk.packed.ev_offset[ti]);
    } else if (tk.kind == smkov::engine::DURATION) {
      gk.packed.dur_cell_meta_id[ti] = push_meta(gk.packed.dur_cell_offset[ti]);
      gk.packed.dur_trig_meta_id[ti] = push_meta(gk.packed.dur_trig_offset[ti]);
    }
  }
  if (gk.packed.has_stop_step) {
    gk.packed.stop_step_meta_id = push_meta(gk.packed.stop_step_offset);
  }
  if (gk.packed.meta.empty())
    gk.packed.meta.push_back(0u);

  std::vector<int> dens_slot(s.S, -1);
  for (int i = 0; i < s.S; ++i) {
    if (!s.st[i].empty && !s.st[i].scalar)
      dens_slot[i] = gk.n_dens_states++;
  }
  gk.supports_2d = (gk.n_dens_states > 0);

  const CohortTopology topo = detail::detect_cohort_topology(s);
  gk.supports_cohort = topo.eligible;
  gk.n_cohort_states = topo.n_cohort;
  gk.n_down_states = topo.n_down;

  LaunchMode active_mode = requested_mode;
  if (active_mode == LaunchMode::GpuCohort && !gk.supports_cohort)
    active_mode = LaunchMode::Gpu1D;
  if (active_mode == LaunchMode::Gpu2DCoop && !gk.supports_2d)
    active_mode = LaunchMode::Gpu1D;
  if (active_mode == LaunchMode::Cpu)
    active_mode = LaunchMode::Gpu1D;
  gk.mode = active_mode;

  const int S = s.S;
  const int E = static_cast<int>(s.exits.size());
  const int NT = static_cast<int>(s.tasks.size());
  const int NA = static_cast<int>(s.atts.size());
  const int Wt = s.Wt;
  const int Kr = s.Kr;
  const int tl = Wt - 1;

  // Map tasks by state for single-pass fused cell loops.
  std::vector<std::vector<int>> state_tasks(S);
  std::vector<bool> state_needs_mf(S, false);
  bool has_dur_tasks = false;
  for (int i = 0; i < NT; ++i) {
    const int st_i = s.tasks[i].state;
    state_tasks[st_i].push_back(i);
    if (s.tasks[i].kind == smkov::engine::DURATION) {
      has_dur_tasks = true;
    }
    if (s.tasks[i].kind == smkov::engine::STATE_RATE && !s.st[st_i].empty &&
        !s.st[st_i].exits.empty()) {
      state_needs_mf[st_i] = true;
    }
  }
  int max_red_ch = 1;
  for (int i = 0; i < S; ++i) {
    if (dens_slot[i] < 0)
      continue;
    int ch = static_cast<int>(s.st[i].exits.size());
    for (int ti : state_tasks[i]) {
      if (s.tasks[ti].kind != smkov::engine::DURATION)
        ++ch;
    }
    if (ch > max_red_ch)
      max_red_ch = ch;
  }
  gk.max_red_channels = std::min(8, max_red_ch);

  std::ostringstream os;
  os << detail::math_preamble(prec) << "\n";
  if (tables.uses_table) {
    os << detail::table_opencl_constants() << detail::kTableOpenclHelpers << "\n";
  }
  if (tables.uses_xgb) {
    os << detail::xgboost_opencl_constants() << detail::kXgboostOpenclHelpers << "\n";
  }
  if (!tables.ir_functions.empty()) {
    os << detail::kIrOpenclHelpers << "\n";
    for (const auto& function : tables.ir_functions)
      os << function.source << "\n";
    for (const auto& group_source : tables.ir_group_sources)
      os << group_source << "\n";
  }
  os << "#define SM_S " << S << "\n";
  os << "#define SM_E " << std::max(1, E) << "\n";
  os << "#define SM_WT " << Wt << "\n";
  os << "#define SM_KR " << Kr << "\n";
  os << "#define SM_TL " << tl << "\n";
  os << "#define SM_N_DENS " << std::max(1, gk.n_dens_states) << "\n";
  os << "#define SM_HAS_TAIL " << (s.has_tail ? 1 : 0) << "\n";
  os << "#define SM_REC_MASK " << s.rec_mask << "\n";
  os << "#define SM_N_STREAM " << s.n_stream << "\n";
  os << "#define SM_N_TERM " << s.n_terminal << "\n\n";

  std::vector<bool> edge_has_lump(static_cast<std::size_t>(std::max(1, E)), false);
  for (int ti = 0; ti < NT; ++ti) {
    if (s.tasks[ti].kind == smkov::engine::TRANSITION_LUMP && s.st[s.tasks[ti].state].incoming) {
      edge_has_lump[static_cast<std::size_t>(s.tasks[ti].exit)] = true;
    }
  }

  // Helper to emit the common Step 2 + Step 3 post-cell + Step 4 block.
  auto emit_scalar_phase234 = [&](std::ostringstream& out, const char* ind, bool cohort_pass1,
                                  bool inline_raw = false) {
    // Step 2: inflow survival and same-step chaining
    for (int i = 0; i < S; ++i) {
      if (!s.st[i].incoming)
        continue;
      if (!inline_raw)
        out << ind << "sm_real raw_" << i << " = SM_C(0.0);\n";
      out << ind << "sm_real surv_in_" << i << " = SM_C(0.0), next0_" << i << " = SM_C(0.0), next1_"
          << i << " = SM_C(0.0);\n";
    }
    for (int e = 0; e < E; ++e) {
      if (edge_has_lump[static_cast<std::size_t>(e)])
        out << ind << "sm_real chained_" << e << " = SM_C(0.0);\n";
    }
    for (int i = 0; i < S; ++i) {
      for (int e : s.st[i].exits) {
        const int tgt = s.exits[e].target;
        if (!inline_raw && !s.st[i].empty && !(cohort_pass1 && topo.is_cohort[i])) {
          out << ind << "raw_" << tgt << " += exit_sum_" << e << ";\n";
        }
        if (s.st[i].has_point)
          out << ind << "raw_" << tgt << " += pv_" << i << " * ph_" << e << " * ptf_" << i << ";\n";
      }
    }
    for (int i = 0; i < S; ++i) {
      if (!s.st[i].incoming)
        continue;
      if (!s.st[i].exits.empty()) {
        if (inline_raw) {
          out << ind << "if (raw_" << i << " != SM_C(0.0)) {\n";
          out << ind << "  sm_real tot0_loc = SM_C(0.0);\n";
          for (int e : s.st[i].exits) {
            out << ind << "  const sm_real dh0_" << e << " = sm_clip(h * "
                << detail::emit_expr(s.exits[e].grid, gk.packed, "b", "n", "0") << ");\n"
                << ind << "  tot0_loc += dh0_" << e << ";\n";
          }
          out << ind << "  const sm_real ht = SM_C(0.5) * tot0_loc;\n";
        } else {
          out << ind << "{\n";
          out << ind << "  const sm_real ht = SM_C(0.5) * tot0_" << i << ";\n";
        }
        out << ind << "  const sm_real hs = exp(-ht);\n";
        out << ind << "  const sm_real htf = sm_transfer_factor(ht);\n";
        out << ind << "  const sm_real sv = raw_" << i << " * hs;\n";
        out << ind << "  surv_in_" << i << " += sv;\n";
        out << ind << "  const sm_real z = SM_C(0.5) * sv;\n";
        out << ind << "  next0_" << i << " += z;\n";
        out << ind << "  next1_" << i << " += sv - z;\n";
        for (int e : s.st[i].exits) {
          if (edge_has_lump[static_cast<std::size_t>(e)]) {
            out << ind << "  chained_" << e << " = raw_" << i << " * (SM_C(0.5) * dh0_" << e
                << ") * htf;\n";
            out << ind << "  next0_" << s.exits[e].target << " += chained_" << e << ";\n";
          } else {
            out << ind << "  next0_" << s.exits[e].target << " += raw_" << i
                << " * (SM_C(0.5) * dh0_" << e << ") * htf;\n";
          }
        }
        out << ind << "}\n";
      } else {
        out << ind << "{\n";
        out << ind << "  surv_in_" << i << " += raw_" << i << ";\n";
        out << ind << "  const sm_real z = SM_C(0.5) * raw_" << i << ";\n";
        out << ind << "  next0_" << i << " += z;\n";
        out << ind << "  next1_" << i << " += raw_" << i << " - z;\n";
        out << ind << "}\n";
      }
    }

    // Step 3: finish task cashflows (point + inflow + chain + duration) & views
    if (NT > 0) {
      for (int i = 0; i < NT; ++i) {
        const auto& tk = s.tasks[i];
        const int st_i = tk.state;
        const auto& sd = s.st[st_i];
        const bool skip_grid = cohort_pass1 && topo.is_cohort[st_i];
        if (tk.kind == smkov::engine::STATE_RATE) {
          if (!sd.empty && !skip_grid)
            out << ind << "task_c_" << i << " *= h;\n";
          if (sd.has_point) {
            out << ind << "task_c_" << i << " += h * (pi_" << st_i << " * exp(ls_" << st_i
                << " - SM_C(0.5) * ptotal_" << st_i << ")) * "
                << detail::emit_expr(tk.point, gk.packed, "b", "n", "0") << ";\n";
          }
          if (sd.incoming) {
            out << ind << "task_c_" << i << " += SM_C(0.5) * h * surv_in_" << st_i << " * "
                << detail::emit_expr(tk.inflow, gk.packed, "b", "n", "0") << ";\n";
          }
        } else if (tk.kind == smkov::engine::TRANSITION_LUMP) {
          const int e = tk.exit;
          if (sd.has_point) {
            out << ind << "task_c_" << i << " += pv_" << st_i << " * ph_" << e << " * ptf_" << st_i
                << " * " << detail::emit_expr(tk.point, gk.packed, "b", "n", "0") << ";\n";
          }
          if (sd.incoming) {
            out << ind << "task_c_" << i << " += chained_" << e << " * "
                << detail::emit_expr(tk.chain, gk.packed, "b", "n", "0") << ";\n";
          }
        } else if (tk.kind == smkov::engine::SCHEDULED) {
          if (sd.has_point) {
            out << ind << "if (ints[meta[" << gk.packed.ev_meta_id[i]
                << "] + (size_t)b] == n) task_c_" << i << " += pv_" << st_i << " * "
                << detail::emit_expr(tk.point, gk.packed, "b", "n", "0") << ";\n";
          }
        } else {  // DURATION
          out << ind << "{\n";
          if (sd.has_point) {
            out << ind << "  const int dtrig = ints[meta[" << gk.packed.dur_trig_meta_id[i]
                << "] + (size_t)b];\n";
            out << ind << "  const int pon = (dtrig == n);\n";
          }
          if (skip_grid) {
            if (sd.has_point) {
              out << ind << "  if (pon) task_c_" << i << " += pv_" << st_i << " * "
                  << detail::emit_expr(tk.value, gk.packed, "b", "n", "0") << ";\n";
            }
          } else {
            out << ind << "  if (dur_on_" << i << (sd.has_point ? " || pon" : "") << ") {\n";
            out << ind << "    const sm_real pay = "
                << detail::emit_expr(tk.value, gk.packed, "b", "n", "0") << ";\n";
            out << ind << "    if (dur_on_" << i << ") task_c_" << i << " += dur_mass_" << i
                << " * pay;\n";
            if (sd.has_point)
              out << ind << "    if (pon) task_c_" << i << " += pv_" << st_i << " * pay;\n";
            out << ind << "  }\n";
          }
          out << ind << "}\n";
        }
      }
      for (int a = 0; a < NA; ++a) {
        const auto& att = s.atts[a];
        out << ind << "const sm_real att_c_" << a << " = task_c_" << att.task;
        if (att.weight.present())
          out << " * " << detail::emit_expr(att.weight, gk.packed, "b", "n", "0");
        out << ";\n";
      }
      for (const auto& vw : s.views) {
        out << ind << "{\n";
        out << ind << "  const sm_real wm = "
            << (vw.w_mid.present() ? detail::emit_expr(vw.w_mid, gk.packed, "b", "n", "0")
                                   : std::string("SM_C(1.0)"))
            << ";\n";
        out << ind << "  const sm_real wl = "
            << (vw.w_left.present() ? detail::emit_expr(vw.w_left, gk.packed, "b", "n", "0")
                                    : std::string("SM_C(1.0)"))
            << ";\n";
        std::size_t coeff_cursor =
            gk.packed.view_coeffs_offset + static_cast<std::size_t>(vw.coeff_offset);
        for (std::size_t j = 0; j < vw.sources.size(); ++j) {
          out << ind << "  { sm_real mid = SM_C(0.0), ev = SM_C(0.0);";
          for (std::size_t k = 0; k < vw.sources[j].size(); ++k) {
            const int ai = vw.sources[j][k];
            const std::size_t cidx = vw.has_coeffs ? coeff_cursor++ : 0u;
            emit_view_term(out, s.atts[ai].event ? "ev" : "mid", "att_c_", ai, vw.has_coeffs, cidx);
          }
          const int slot = vw.offset + static_cast<int>(j);
          out << (vw.terminal ? " term_" : " strm_") << slot << " += mid * wm + ev * wl; }\n";
        }
        out << ind << "}\n";
      }
    }

    // Step 4: advance point masses
    for (int i = 0; i < S; ++i) {
      if (!s.st[i].has_point)
        continue;
      out << ind << "ls_" << i << " -= ptotal_" << i << ";\n";
      out << ind << "pv_" << i << " = pi_" << i << " * exp(ls_" << i << ");\n";
    }
    // Scalar density advance (survival already applied in emit_scalar_state)
    for (int i = 0; i < S; ++i) {
      if (!s.st[i].scalar)
        continue;
      out << ind << "ds_" << i << " += next0_" << i << " + next1_" << i << ";\n";
    }
  };

  // ---- Pieces shared by the per-individual kernels ------------------------------
  // `coop` marks the 2D kernel, whose work-group lanes share one individual:
  // there, per-individual scalar work runs on lane 0 and cell loops are strided.
  const char* const kLane0 = "if (lid == 0) ";
  auto lane0 = [&](bool coop) { return coop ? kLane0 : ""; };
  auto kr_loop = [&](bool coop) {
    return coop ? "for (int k = lid; k < SM_KR; k += lsz)" : "for (int k = 0; k < SM_KR; ++k)";
  };

  // Signature and per-individual prologue. `state_bufs` are the kernel's
  // density or inflow buffers; the cohort pass also takes the cohort stride.
  auto emit_kernel_head = [&](const char* name, std::initializer_list<const char*> state_bufs,
                              bool coop, bool with_stride) {
    os << "__kernel void " << name << "(\n"
       << "    __global const sm_real* restrict tables,\n"
       << "    __global const int* restrict ints,\n"
       << "    __constant ulong* meta,\n"
       << "    __global const sm_real* restrict init0,\n";
    for (const char* buf : state_bufs)
      os << "    __global sm_real* " << buf << ",\n";
    os << "    __global sm_real* rec0,\n"
       << "    __global sm_real* rec1,\n"
       << "    __global sm_real* rec2,\n"
       << "    __global sm_real* rec3,\n"
       << "    __global sm_real* rec4,\n"
       << "    __global sm_real* stream_rec,\n"
       << "    __global sm_real* terminal_out,\n";
    if (coop)
      os << "    __local sm_real* s_red,\n";
    os << "    const int b0, const int chunk_B, " << (with_stride ? "const int stride, " : "")
       << "const int N, const int rec_every, const sm_real h) {\n"
       << "  (void)meta;\n"
       << "  const int lb = (int)" << (coop ? "get_group_id(0)" : "get_global_id(0)") << ";\n"
       << "  if (lb >= chunk_B) return;\n";
    if (coop) {
      os << "  const int lid = (int)get_local_id(0);\n"
         << "  const int lsz = (int)get_local_size(0);\n";
    }
    os << "  const int b = b0 + lb;\n"
       << "  const int R = 1 + (N - 1) / rec_every;\n"
       << "  const int n_stop = "
       << (gk.packed.has_stop_step
               ? ("ints[meta[" + std::to_string(gk.packed.stop_step_meta_id) + "] + (size_t)b]")
               : "N")
       << ";\n"
       << "  const size_t T = (size_t)R + 1UL;\n"
       << "  const size_t cB = (size_t)chunk_B;\n";
  };

  // Initial masses and outputs of one individual; `zero_density(slot, i)`
  // clears the density rows of state i.
  auto emit_individual_init = [&](auto&& zero_density) {
    for (int i = 0; i < S; ++i) {
      if (s.st[i].has_point) {
        os << "  const sm_real pi_" << i << " = init0[(size_t)b * SM_S + " << i << "];\n";
        os << "  sm_real pv_" << i << " = pi_" << i << ", ls_" << i << " = SM_C(0.0);\n";
      }
      if (s.st[i].scalar)
        os << "  sm_real ds_" << i << " = SM_C(0.0);\n";
      if (dens_slot[i] >= 0)
        zero_density(dens_slot[i], i);
    }
    for (int j = 0; j < s.n_stream; ++j)
      os << "  sm_real strm_" << j << " = SM_C(0.0);\n";
    for (int j = 0; j < s.n_terminal; ++j)
      os << "  sm_real term_" << j << " = SM_C(0.0);\n";
  };

  // Record 0 of every recorded output: the initial point masses.
  auto emit_initial_records = [&](bool coop) {
    if (s.rec_mask == 0)
      return;
    for (int i = 0; i < S; ++i) {
      os << "  { const size_t at = T * ((size_t)lb + cB * " << i << "UL);\n";
      if (coop)
        os << "    if (lid == 0) {\n";
      if (s.rec_mask & 1)
        os << "    rec0[at] = " << (s.st[i].has_point ? ("pv_" + std::to_string(i)) : "SM_C(0.0)")
           << ";\n";
      if (s.rec_mask & 2)
        os << "    rec1[at] = SM_C(0.0);\n";
      if (s.rec_mask & 4)
        os << "    rec2[at] = "
           << (s.st[i].has_point ? ("pv_" + std::to_string(i))
                                 : ("init0[(size_t)b * SM_S + " + std::to_string(i) + "]"))
           << ";\n";
      if (s.rec_mask & 8)
        os << "    rec3[at] = SM_C(0.0);\n";
      if (coop)
        os << "    }\n";
      if (s.rec_mask & 16) {
        os << "    const size_t str4 = T * cB * (size_t)SM_S;\n"
           << "    " << kr_loop(coop) << " rec4[at + str4 * (size_t)k] = SM_C(0.0);\n";
      }
      os << "  }\n";
    }
  };

  // Per-step accumulators. The cohort pass leaves a cohort state's duration
  // events to the evolve pass.
  auto emit_step_locals = [&](bool coop, bool cohort_pass1, bool inline_raw = false) {
    for (int i = 0; i < S; ++i) {
      if (s.st[i].has_point) {
        os << "    sm_real ptotal_" << i << " = SM_C(0.0)";
        if (!s.st[i].exits.empty())
          os << ", ptf_" << i << " = SM_C(1.0)";
        os << ";\n";
      }
      if (!inline_raw && !s.st[i].empty && !s.st[i].exits.empty())
        os << "    sm_real tot0_" << i << " = SM_C(0.0);\n";
      if (inline_raw && s.st[i].incoming)
        os << "    sm_real raw_" << i << " = SM_C(0.0);\n";
    }
    for (int e = 0; e < E; ++e) {
      const int src = s.exits[e].source;
      const bool need_ph = s.st[src].has_point;
      const bool need_ex = !inline_raw && !s.st[src].empty;
      if (!need_ph && !need_ex)
        continue;
      os << "    sm_real ";
      bool first = true;
      if (need_ph) {
        os << "ph_" << e << " = SM_C(0.0)";
        first = false;
      }
      if (need_ex) {
        if (!first)
          os << ", ";
        os << "exit_sum_" << e << " = SM_C(0.0), dh0_" << e << " = SM_C(0.0)";
      }
      os << ";\n";
    }
    for (int i = 0; i < NT; ++i) {
      os << "    sm_real task_c_" << i << " = SM_C(0.0);\n";
      if (s.tasks[i].kind == smkov::engine::DURATION &&
          !(cohort_pass1 && topo.is_cohort[s.tasks[i].state])) {
        os << "    sm_real dur_mass_" << i << " = SM_C(0.0); int dur_on_" << i << " = 0;\n";
        if (coop) {
          os << "    if (lid == 0) { s_dur_mass[" << i << "] = SM_C(0.0); s_dur_on[" << i
             << "] = 0; }\n";
        }
      }
    }
    if (coop && has_dur_tasks)
      os << "    barrier(CLK_LOCAL_MEM_FENCE);\n";
  };

  // Hazards and transfer factor of state i's point mass.
  auto emit_point_hazards = [&](int i, bool coop) {
    const auto& sd = s.st[i];
    if (!sd.has_point || sd.exits.empty())
      return;
    if (coop)
      os << "    if (lid == 0) {\n";
    for (int e : sd.exits) {
      os << "    ph_" << e << " = sm_clip(h * "
         << detail::emit_expr(s.exits[e].point, gk.packed, "b", "n", "0") << ");\n"
         << "    ptotal_" << i << " += ph_" << e << ";\n";
    }
    os << "    ptf_" << i << " = sm_transfer_factor(ptotal_" << i << ");\n";
    if (coop)
      os << "    }\n";
  };

  // One step of a state whose density is a single number (duration-uniform).
  auto emit_scalar_state = [&](int i, bool coop, bool inline_raw = false) {
    const auto& sd = s.st[i];
    os << "    " << lane0(coop) << "{\n"
       << "      const sm_real d = ds_" << i << ";\n"
       << "      sm_real tot = SM_C(0.0), em = SM_C(0.0), tf = SM_C(1.0);\n";
    for (int e : sd.exits) {
      os << "      const sm_real dh_" << e << " = sm_clip(h * "
         << detail::emit_expr(s.exits[e].grid, gk.packed, "b", "n", "0") << ");\n"
         << "      tot += dh_" << e << ";\n";
      if (!inline_raw)
        os << "      dh0_" << e << " = dh_" << e << ";\n";
    }
    if (!sd.exits.empty()) {
      os << "      sm_survival_one(tot, &em, &tf);\n";
      if (!inline_raw)
        os << "      tot0_" << i << " = tot;\n";
      for (int e : sd.exits) {
        if (inline_raw) {
          os << "      const sm_real ex_" << e << " = d * (dh_" << e << " * tf);\n"
             << "      raw_" << s.exits[e].target << " += ex_" << e << ";\n";
        } else {
          os << "      exit_sum_" << e << " = d * (dh_" << e << " * tf);\n";
        }
      }
    }
    if (state_needs_mf[i])
      os << "      const sm_real mf = sm_half_survival(tot, em);\n";
    for (int ti : state_tasks[i]) {
      const auto& tk = s.tasks[ti];
      if (tk.kind == smkov::engine::STATE_RATE) {
        os << "      task_c_" << ti << " += " << (sd.exits.empty() ? "d" : "(d * mf)") << " * "
           << detail::emit_expr(tk.grid, gk.packed, "b", "n", "0") << ";\n";
      } else if (tk.kind == smkov::engine::TRANSITION_LUMP) {
        os << "      task_c_" << ti << " += " << (inline_raw ? "ex_" : "exit_sum_") << tk.exit
           << " * " << detail::emit_expr(tk.grid, gk.packed, "b", "n", "0") << ";\n";
      } else if (tk.kind == smkov::engine::SCHEDULED) {
        os << "      if (ints[meta[" << gk.packed.ev_meta_id[ti] << "] + (size_t)b] == n) task_c_"
           << ti << " += d * " << detail::emit_expr(tk.grid, gk.packed, "b", "n", "0") << ";\n";
      }
    }
    if (!sd.exits.empty())
      os << "      ds_" << i << " = sm_survive_em(d, em);\n";
    os << "    }\n";
  };

  // The exit hazards of state i at duration 0, for the inflow of a step whose
  // density row has no mass at cell 0. `ind` indents the emitted lines.
  auto emit_hazards_at_zero = [&](int i, const char* ind, bool accumulate_in_place = false) {
    if (!accumulate_in_place)
      os << ind << "sm_real tot = SM_C(0.0);\n";
    for (int e : s.st[i].exits) {
      os << ind << (accumulate_in_place ? "dh0_" : "const sm_real dh_") << e << " = sm_clip(h * "
         << detail::emit_expr(s.exits[e].grid, gk.packed, "b", "n", "0") << ");\n";
      if (accumulate_in_place)
        os << ind << "tot0_" << i << " += dh0_" << e << ";\n";
      else
        os << ind << "tot += dh_" << e << "; dh0_" << e << " = dh_" << e << ";\n";
    }
    if (!accumulate_in_place)
      os << ind << "tot0_" << i << " = tot;\n";
  };

  // Write the streams of record r and reset them.
  auto emit_step_streams = [&](bool coop) {
    if (s.n_stream == 0)
      return;
    if (coop)
      os << "      if (lid == 0) {\n";
    os << "      const size_t soff = ((size_t)lb * (size_t)R + (size_t)(r - 1)) * "
          "(size_t)SM_N_STREAM;\n";
    for (int j = 0; j < s.n_stream; ++j) {
      os << "      stream_rec[soff + " << j << "UL] = strm_" << j << "; strm_" << j
         << " = SM_C(0.0);\n";
    }
    if (coop)
      os << "      }\n";
  };

  // After the step loop: the partial last stream record, zero streams and NaN
  // records past the individual's stop step, and the terminal values.
  auto emit_kernel_tail = [&](bool coop) {
    if (s.n_stream > 0) {
      os << "  " << lane0(coop) << "{ const int r_full = n_stop / rec_every;\n"
         << "    int r_zero = r_full;\n"
         << "    if ((n_stop % rec_every) != 0) {\n"
         << "      const size_t soff = ((size_t)lb * (size_t)R + (size_t)r_full) * "
            "(size_t)SM_N_STREAM;\n";
      for (int j = 0; j < s.n_stream; ++j) {
        os << "      stream_rec[soff + " << j << "UL] = strm_" << j << ";\n";
      }
      os << "      r_zero = r_full + 1;\n"
         << "    }\n"
         << "    for (int rz = r_zero; rz < R; ++rz) {\n"
         << "      const size_t soff = ((size_t)lb * (size_t)R + (size_t)rz) * "
            "(size_t)SM_N_STREAM;\n";
      for (int j = 0; j < s.n_stream; ++j) {
        os << "      stream_rec[soff + " << j << "UL] = SM_C(0.0);\n";
      }
      os << "    }\n"
         << "  }\n";
    }
    if (s.rec_mask != 0) {
      os << "  { const int r_full = n_stop / rec_every;\n"
         << "    if (r_full < R) {\n"
         << "      const sm_real qnan = (sm_real)NAN;\n"
         << "      for (int r = r_full + 1; r <= R; ++r) {\n";
      for (int i = 0; i < S; ++i) {
        os << "        { const size_t at = (size_t)r + T * ((size_t)lb + cB * " << i << "UL);\n";
        if (coop)
          os << "          if (lid == 0) {\n";
        if (s.rec_mask & 1)
          os << "          rec0[at] = qnan;\n";
        if (s.rec_mask & 2)
          os << "          rec1[at] = qnan;\n";
        if (s.rec_mask & 4)
          os << "          rec2[at] = qnan;\n";
        if (s.rec_mask & 8)
          os << "          rec3[at] = qnan;\n";
        if (coop)
          os << "          }\n";
        if (s.rec_mask & 16) {
          os << "          const size_t str4 = T * cB * (size_t)SM_S;\n"
             << "          " << kr_loop(coop) << " rec4[at + str4 * (size_t)k] = qnan;\n";
        }
        os << "        }\n";
      }
      os << "      }\n"
         << "    }\n"
         << "  }\n";
    }
    if (s.n_terminal > 0) {
      if (coop)
        os << "  if (lid == 0) {\n";
      os << "  const size_t toff = (size_t)lb * (size_t)SM_N_TERM;\n";
      for (int j = 0; j < s.n_terminal; ++j)
        os << "  terminal_out[toff + " << j << "UL] = term_" << j << ";\n";
      if (coop)
        os << "  }\n";
    }
  };

  std::vector<std::vector<std::size_t>> state_ir_groups(static_cast<std::size_t>(std::max(0, S)));
  for (std::size_t gi = 0; gi < tables.ir_groups.size(); ++gi) {
    const int st_i = tables.ir_groups[gi].state;
    if (st_i >= 0 && st_i < S)
      state_ir_groups[static_cast<std::size_t>(st_i)].push_back(gi);
  }
  auto emit_state_ir_groups = [&](std::ostream& out, int state, const char* indent,
                                  const char* n_var,
                                  const char* k_expr) -> detail::FactorOverrides {
    detail::FactorOverrides overrides;
    for (const std::size_t gi : state_ir_groups[static_cast<std::size_t>(state)]) {
      const auto& grp = tables.ir_groups[gi];
      out << indent << "sm_real ";
      for (int o = 0; o < grp.outputs; ++o) {
        if (o > 0)
          out << ", ";
        out << "rg_" << gi << "_" << o;
      }
      out << ";\n";
      const std::size_t par_id = gk.packed.table_meta_id.at(grp.par);
      const std::size_t ir_x_id = gk.packed.ir_x_meta_id.at({grp.x, grp.nx});
      out << indent << "sm_ir_grp_" << grp.fn_id << "("
          << detail::emit_coord(grp.t, gk.packed, "b", n_var, k_expr) << ", "
          << detail::emit_coord(grp.d, gk.packed, "b", n_var, k_expr) << ", tables + meta["
          << ir_x_id << "]";
      if (grp.nx != 0)
        out << " + (size_t)(b) * meta[" << (ir_x_id + 1u) << "]";
      out << ", (int)meta[" << (ir_x_id + 2u) << "], tables + meta[" << par_id << "]";
      for (int o = 0; o < grp.outputs; ++o) {
        out << ", &rg_" << gi << "_" << o;
      }
      out << ");\n";
      for (const auto& [factor_ptr, out_idx] : grp.members) {
        overrides.emplace(factor_ptr, "rg_" + std::to_string(gi) + "_" + std::to_string(out_idx));
      }
    }
    return overrides;
  };

  // The cooperative pass writes lane-private reductions and starts its row in
  // D_CUR. The 1D pass accumulates directly into local ex_e variables and reads its in-place SoA row.
  const auto emit_density_cell = [&](std::ostream& out, int state, int slot,
                                     detail::HoistScope& hoist, bool coop, bool tail) {
    const auto& sd = s.st[state];
    const char* indent = coop ? "          " : "        ";
    const char* hoist_indent = coop ? "        " : "      ";
    const char* cell = tail ? "SM_TL" : "k";
    const detail::FactorOverrides group_overrides =
        emit_state_ir_groups(out, state, indent, "n", cell);
    const detail::FactorOverrides* ov = group_overrides.empty() ? nullptr : &group_overrides;
    const auto grid = [&](const auto& expression) {
      return detail::emit_expr_hoisted(expression, gk.packed, "b", "n", cell, hoist, hoist_indent,
                                       ov);
    };
    out << indent << "const sm_real d = " << (coop ? "D_CUR(" : "D_SO(") << slot << ", " << cell
        << ");\n";
    if (!sd.exits.empty()) {
      out << indent << "sm_real tot = SM_C(0.0), em = SM_C(0.0), tf = SM_C(1.0);\n";
      for (int exit : sd.exits) {
        out << indent << "const sm_real dh_" << exit << " = sm_clip(h * "
            << grid(s.exits[exit].grid) << ");";
        if (coop)
          out << " ";
        else
          out << "\n" << indent;
        out << "tot += dh_" << exit << ";\n";
      }
      out << indent << "sm_survival_one(tot, &em, &tf);\n";
      for (int exit : sd.exits)
        out << indent << (coop ? "p_ex_" : "ex_") << exit << " += d * (dh_" << exit << " * tf);\n";
      if (!tail && coop) {
        out << indent << "if (k == 0) { tot0_" << state << " = tot;";
        for (int exit : sd.exits)
          out << " dh0_" << exit << " = dh_" << exit << ";";
        out << " }\n";
      }
    }
    if (state_needs_mf[state])
      out << indent << "const sm_real mf = sm_half_survival(tot, em);\n";
    for (int task : state_tasks[state]) {
      const auto& tk = s.tasks[task];
      if (tk.kind == smkov::engine::DURATION) {
        if (!tail && coop) {
          out << indent << "if (k == dc_" << task << ") { s_dur_mass[" << task << "] = d; s_dur_on["
              << task << "] = 1; }\n";
        } else if (!tail) {
          out << indent << "if ((k) == dc_" << task << ") { dur_mass_" << task << " = d; dur_on_"
              << task << " = 1; }\n";
        }
        continue;
      }
      out << indent;
      if (tk.kind == smkov::engine::SCHEDULED)
        out << "if (ev_on_" << task << ") ";
      out << (coop ? "p_tc_" : "task_c_") << task << " += ";
      if (tk.kind == smkov::engine::TRANSITION_LUMP)
        out << "(d * dh_" << tk.exit << " * tf)";
      else
        out << (tk.kind == smkov::engine::STATE_RATE && !sd.exits.empty() ? "(d * mf)" : "d");
      out << " * " << grid(tk.grid) << ";\n";
    }
    out << indent << (coop && tail ? "tail_cell = " : "const sm_real sur = ")
        << (sd.exits.empty() ? "d" : "sm_survive_em(d, em)") << ";\n";
  };

  // ============================================================================
  // KERNEL 1: smkov_solve_1d (1 work-item per individual, coalesced SoA)
  // ============================================================================
  if (active_mode == LaunchMode::Gpu1D) {
    emit_kernel_head("smkov_solve_1d", {"dens"}, /*coop=*/false, /*with_stride=*/false);
    os << "#define D_SO(sl, k) dens[(((size_t)(sl) * (size_t)SM_WT + (size_t)(k)) * cB + "
          "(size_t)lb)]\n";
    emit_individual_init([&](int sl, int) {
      os << "  for (int k = 0; k < SM_WT; ++k) D_SO(" << sl << ", k) = SM_C(0.0);\n";
    });
    emit_initial_records(false);

    for (int i = 0; i < S; ++i) {
      if (dens_slot[i] >= 0) {
        os << "  int act_lo_" << i << " = 0, act_hi_" << i << " = 0, act_tail_" << i << " = 0;\n";
      }
    }
    os << "  for (int n = 0; n < n_stop; ++n) {\n";
    emit_step_locals(false, false, /*inline_raw=*/true);

    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      emit_point_hazards(i, false);
      if (sd.empty)
        continue;

      if (sd.scalar) {
        emit_scalar_state(i, false, /*inline_raw=*/true);
        continue;
      }

      const int sl = dens_slot[i];
      bool kconst_exits = !sd.exits.empty();
      for (int exit : sd.exits) {
        for (const auto& term : s.exits[exit].grid.terms) {
          for (const auto& fac : term) {
            if (fac.fn != nullptr ? fac.d.sk != 0 : fac.sk != 0)
              kconst_exits = false;
          }
        }
      }
      detail::HoistScope hoist;
      std::ostringstream body_os;
      if (kconst_exits) {
        body_os << "        sm_real tot = SM_C(0.0), em = SM_C(0.0), tf = SM_C(1.0);\n";
        for (int exit : sd.exits) {
          body_os << "        const sm_real dh_" << exit << " = sm_clip(h * "
                  << detail::emit_expr_hoisted(s.exits[exit].grid, gk.packed, "b", "n", "0", hoist,
                                               "      ", nullptr)
                  << ");\n"
                  << "        tot += dh_" << exit << ";\n";
        }
        body_os << "        sm_survival_one(tot, &em, &tf);\n";
        if (state_needs_mf[i])
          body_os << "        const sm_real mf = sm_half_survival(tot, em);\n";
        body_os << "        sm_real d_sum = SM_C(0.0);\n";
        auto emit_kconst_cell = [&](const char* cell, bool is_tail) {
          const char* ind = "          ";
          body_os << ind << "const sm_real d = D_SO(" << sl << ", " << cell << ");\n"
                  << ind << "d_sum += d;\n";
          for (int task : state_tasks[i]) {
            const auto& tk = s.tasks[task];
            if (tk.kind == smkov::engine::DURATION) {
              if (!is_tail) {
                body_os << ind << "if ((k) == dc_" << task << ") { dur_mass_" << task
                        << " = d; dur_on_" << task << " = 1; }\n";
              }
              continue;
            }
            body_os << ind;
            if (tk.kind == smkov::engine::SCHEDULED)
              body_os << "if (ev_on_" << task << ") ";
            body_os << "task_c_" << task << " += ";
            if (tk.kind == smkov::engine::TRANSITION_LUMP)
              body_os << "(d * dh_" << tk.exit << " * tf)";
            else
              body_os << (tk.kind == smkov::engine::STATE_RATE ? "(d * mf)" : "d");
            body_os << " * "
                    << detail::emit_expr_hoisted(tk.grid, gk.packed, "b", "n", cell, hoist,
                                                 "      ", nullptr)
                    << ";\n";
          }
          body_os << ind << "const sm_real sur = sm_survive_em(d, em);\n";
        };
        if (s.has_tail) {
          body_os << "        sm_real tail_sur = SM_C(0.0);\n"
                  << "        if (tnz_s) {\n";
          emit_kconst_cell("SM_TL", true);
          body_os << "          tail_sur = sur;\n"
                  << "        }\n";
        }
        body_os << "        sm_real s_last = SM_C(0.0);\n"
                << "        for (int k = hi_s - 1; k >= lo_s; --k) {\n";
        emit_kconst_cell("k", false);
        if (Wt == 1) {
          body_os << "          D_SO(" << sl << ", 0) = sur;\n";
        } else if (s.has_tail) {
          body_os << "          if (k == SM_WT - 2) D_SO(" << sl
                  << ", SM_WT - 1) = tail_sur + sur;\n"
                  << "          else D_SO(" << sl << ", k + 1) = sur;\n";
        } else {
          body_os << "          if (k == SM_WT - 1) s_last = sur;\n"
                  << "          else if (k == SM_WT - 2) D_SO(" << sl
                  << ", SM_WT - 1) = (hi_s == SM_WT ? s_last : SM_C(0.0)) + sur;\n"
                  << "          else D_SO(" << sl << ", k + 1) = sur;\n";
        }
        body_os << "        }\n";
        for (int exit : sd.exits) {
          body_os << "        raw_" << s.exits[exit].target << " += d_sum * (dh_" << exit
                  << " * tf);\n";
        }
        if (Wt > 1) {
          body_os << "        if (hi_s > lo_s && lo_s < SM_WT - 1) D_SO(" << sl
                  << ", lo_s) = SM_C(0.0);\n";
        }
        if (s.has_tail && Wt >= 2) {
          body_os << "        if (hi_s < SM_WT - 1) D_SO(" << sl << ", SM_TL) = tail_sur;\n";
        }
      } else {
        auto exit_is_flat = [&](int exit) -> bool {
          for (const auto& term : s.exits[exit].grid.terms) {
            for (const auto& fac : term) {
              if (detail::factor_varies_k(fac))
                return false;
            }
          }
          for (int ti : state_tasks[i]) {
            if (s.tasks[ti].kind == smkov::engine::TRANSITION_LUMP && s.tasks[ti].exit == exit)
              return false;
          }
          return true;
        };
        std::vector<int> flat_exits;
        std::vector<int> var_exits;
        for (int exit : sd.exits) {
          if (exit_is_flat(exit))
            flat_exits.push_back(exit);
          else
            var_exits.push_back(exit);
        }
        if (flat_exits.empty()) {
          for (int exit : sd.exits)
            body_os << "        sm_real ex_" << exit << " = SM_C(0.0);\n";
          if (s.has_tail) {
            body_os << "        sm_real tail_sur = SM_C(0.0);\n"
                    << "        if (tnz_s) {\n";
            emit_density_cell(body_os, i, sl, hoist, /*coop=*/false, /*tail=*/true);
            body_os << "          tail_sur = sur;\n"
                    << "        }\n";
          }
          body_os << "        sm_real s_last = SM_C(0.0);\n"
                  << "        for (int k = hi_s - 1; k >= lo_s; --k) {\n";
          emit_density_cell(body_os, i, sl, hoist, /*coop=*/false, /*tail=*/false);
          if (Wt == 1) {
            body_os << "          D_SO(" << sl << ", 0) = sur;\n";
          } else if (s.has_tail) {
            body_os << "          if (k == SM_WT - 2) D_SO(" << sl
                    << ", SM_WT - 1) = tail_sur + sur;\n"
                    << "          else D_SO(" << sl << ", k + 1) = sur;\n";
          } else {
            body_os << "          if (k == SM_WT - 1) s_last = sur;\n"
                    << "          else if (k == SM_WT - 2) D_SO(" << sl
                    << ", SM_WT - 1) = (hi_s == SM_WT ? s_last : SM_C(0.0)) + sur;\n"
                    << "          else D_SO(" << sl << ", k + 1) = sur;\n";
          }
          body_os << "        }\n";
          for (int exit : sd.exits)
            body_os << "        raw_" << s.exits[exit].target << " += ex_" << exit << ";\n";
        } else {
          // Hoist k-invariant exits out of the inner duration loop and fold
          // their exit totals with a single df_sum += d * tf accumulator.
          body_os << "        sm_real t_flat = SM_C(0.0), df_sum = SM_C(0.0);\n";
          for (int exit : var_exits)
            body_os << "        sm_real ex_" << exit << " = SM_C(0.0);\n";
          for (int exit : flat_exits) {
            body_os << "        const sm_real fdh_" << exit << " = sm_clip(h * "
                    << detail::emit_expr_hoisted(s.exits[exit].grid, gk.packed, "b", "n", "0",
                                                 hoist, "      ", nullptr)
                    << ");\n"
                    << "        t_flat += fdh_" << exit << ";\n";
          }
          auto emit_hoisted_cell = [&](const char* cell, bool tail) {
            const char* indent = "          ";
            const detail::FactorOverrides group_overrides =
                emit_state_ir_groups(body_os, i, indent, "n", cell);
            const detail::FactorOverrides* ov =
                group_overrides.empty() ? nullptr : &group_overrides;
            const auto grid = [&](const auto& expression) {
              return detail::emit_expr_hoisted(expression, gk.packed, "b", "n", cell, hoist,
                                               "      ", ov);
            };
            body_os << indent << "const sm_real d = D_SO(" << sl << ", " << cell << ");\n"
                    << indent << "sm_real tot = t_flat, em = SM_C(0.0), tf = SM_C(1.0);\n";
            for (int exit : var_exits) {
              body_os << indent << "const sm_real dh_" << exit << " = sm_clip(h * "
                      << grid(s.exits[exit].grid) << ");\n"
                      << indent << "tot += dh_" << exit << ";\n";
            }
            body_os << indent << "sm_survival_one(tot, &em, &tf);\n"
                    << indent << "df_sum += d * tf;\n";
            for (int exit : var_exits) {
              body_os << indent << "ex_" << exit << " += d * (dh_" << exit << " * tf);\n";
            }
            if (state_needs_mf[i])
              body_os << indent << "const sm_real mf = sm_half_survival(tot, em);\n";
            for (int task : state_tasks[i]) {
              const auto& tk = s.tasks[task];
              if (tk.kind == smkov::engine::DURATION) {
                if (!tail) {
                  body_os << indent << "if ((k) == dc_" << task << ") { dur_mass_" << task
                          << " = d; dur_on_" << task << " = 1; }\n";
                }
                continue;
              }
              body_os << indent;
              if (tk.kind == smkov::engine::SCHEDULED)
                body_os << "if (ev_on_" << task << ") ";
              body_os << "task_c_" << task << " += ";
              if (tk.kind == smkov::engine::TRANSITION_LUMP)
                body_os << "(d * dh_" << tk.exit << " * tf)";
              else
                body_os << (tk.kind == smkov::engine::STATE_RATE ? "(d * mf)" : "d");
              body_os << " * " << grid(tk.grid) << ";\n";
            }
            body_os << indent << "const sm_real sur = sm_survive_em(d, em);\n";
          };
          if (s.has_tail) {
            body_os << "        sm_real tail_sur = SM_C(0.0);\n"
                    << "        if (tnz_s) {\n";
            emit_hoisted_cell("SM_TL", true);
            body_os << "          tail_sur = sur;\n"
                    << "        }\n";
          }
          body_os << "        sm_real s_last = SM_C(0.0);\n"
                  << "        for (int k = hi_s - 1; k >= lo_s; --k) {\n";
          emit_hoisted_cell("k", false);
          if (Wt == 1) {
            body_os << "          D_SO(" << sl << ", 0) = sur;\n";
          } else if (s.has_tail) {
            body_os << "          if (k == SM_WT - 2) D_SO(" << sl
                    << ", SM_WT - 1) = tail_sur + sur;\n"
                    << "          else D_SO(" << sl << ", k + 1) = sur;\n";
          } else {
            body_os << "          if (k == SM_WT - 1) s_last = sur;\n"
                    << "          else if (k == SM_WT - 2) D_SO(" << sl
                    << ", SM_WT - 1) = (hi_s == SM_WT ? s_last : SM_C(0.0)) + sur;\n"
                    << "          else D_SO(" << sl << ", k + 1) = sur;\n";
          }
          body_os << "        }\n";
          for (int exit : flat_exits)
            body_os << "        raw_" << s.exits[exit].target << " += df_sum * fdh_" << exit
                    << ";\n";
          for (int exit : var_exits)
            body_os << "        raw_" << s.exits[exit].target << " += ex_" << exit << ";\n";
        }
        if (Wt > 1) {
          body_os << "        if (hi_s > lo_s && lo_s < SM_WT - 1) D_SO(" << sl
                  << ", lo_s) = SM_C(0.0);\n";
        }
        if (s.has_tail && Wt >= 2) {
          body_os << "        if (hi_s < SM_WT - 1) D_SO(" << sl << ", SM_TL) = tail_sur;\n";
        }
      }

      os << "    {\n";
      for (int ti : state_tasks[i]) {
        const auto& tk = s.tasks[ti];
        if (tk.kind == smkov::engine::SCHEDULED) {
          os << "      const int ev_on_" << ti << " = (ints[meta[" << gk.packed.ev_meta_id[ti]
             << "] + (size_t)b] == n);\n";
        } else if (tk.kind == smkov::engine::DURATION) {
          os << "      const int dc_" << ti << " = ints[meta[" << gk.packed.dur_cell_meta_id[ti]
             << "] + (size_t)b];\n";
        }
      }
      os << "      const int lo_s = act_lo_" << i << ", hi_s = act_hi_" << i
         << ", tnz_s = act_tail_" << i << ";\n"
         << "      if ((hi_s > lo_s) || tnz_s) {\n";
      os << hoist.decls.str();
      os << body_os.str();
      os << "      }\n"
         << "    }\n";
    }

    emit_scalar_phase234(os, "    ", false, /*inline_raw=*/true);

    for (int i = 0; i < S; ++i) {
      if (dens_slot[i] < 0)
        continue;
      const int sl = dens_slot[i];
      if (Wt == 1) {
        os << "    D_SO(" << sl << ", 0) += next0_" << i << " + next1_" << i << ";\n"
           << "    act_lo_" << i << " = 0; act_hi_" << i << " = (D_SO(" << sl
           << ", 0) != SM_C(0.0)) ? 1 : 0; act_tail_" << i << " = 0;\n";
      } else {
        os << "    D_SO(" << sl << ", 0) = next0_" << i << ";\n"
           << "    D_SO(" << sl << ", 1) += next1_" << i << ";\n"
           << "    {\n"
           << "      int nlo = 0, nhi = 0, ntl = 0;\n"
           << "      if (act_hi_" << i << " > act_lo_" << i << ") {\n"
           << "        nlo = act_lo_" << i << " + 1;\n"
           << "        nhi = act_hi_" << i << " + 1;\n"
           << "        if (nhi > SM_KR) nhi = SM_KR;\n"
           << "        if (nlo >= SM_KR) { nlo = 0; nhi = 0; }\n"
           << "      }\n";
        if (s.has_tail) {
          os << "      ntl = (D_SO(" << sl << ", SM_TL) != SM_C(0.0)) ? 1 : 0;\n";
        }
        os << "      if (next0_" << i
           << " != SM_C(0.0)) { if (nhi == nlo) { nlo = 0; nhi = 1; } else nlo = 0; }\n"
           << "      if (next1_" << i << " != SM_C(0.0)) {\n";
        if (s.has_tail && Kr == 1) {
          os << "        ntl = (D_SO(" << sl << ", 1) != SM_C(0.0)) ? 1 : 0;\n";
        } else {
          os << "        if (nhi == nlo) { nlo = 1; nhi = 2; } else { if (1 < nlo) nlo = 1; if (2 "
                "> nhi) nhi = 2; }\n";
        }
        os << "      }\n"
           << "      while (nlo < nhi && D_SO(" << sl << ", nlo) == SM_C(0.0)) ++nlo;\n"
           << "      while (nhi > nlo && D_SO(" << sl << ", nhi - 1) == SM_C(0.0)) --nhi;\n"
           << "      if (nlo == nhi) { nlo = 0; nhi = 0; }\n"
           << "      act_lo_" << i << " = nlo; act_hi_" << i << " = nhi; act_tail_" << i
           << " = ntl;\n"
           << "    }\n";
      }
    }

    os << "    if ((n + 1) % rec_every == 0) {\n"
       << "      const int r = (n + 1) / rec_every;\n";
    if (s.rec_mask != 0) {
      for (int i = 0; i < S; ++i) {
        os << "      { const size_t at = (size_t)r + T * ((size_t)lb + cB * " << i << "UL);\n";
        if (s.rec_mask & 3) {
          if (s.st[i].empty) {
            os << "        const sm_real v = SM_C(0.0);\n";
          } else if (s.st[i].scalar) {
            os << "        const sm_real v = ds_" << i << ";\n";
          } else {
            os << "        sm_real v = SM_C(0.0); for (int k = act_lo_" << i << "; k < act_hi_" << i
               << "; ++k) v += D_SO(" << dens_slot[i] << ", k);\n";
            if (s.has_tail) {
              os << "        if (act_tail_" << i << ") v += D_SO(" << dens_slot[i] << ", SM_TL);\n";
            }
          }
          if (s.rec_mask & 2)
            os << "        rec1[at] = v;\n";
          if (s.rec_mask & 1)
            os << "        rec0[at] = "
               << (s.st[i].has_point ? ("v + pv_" + std::to_string(i)) : "v") << ";\n";
        }
        if (s.rec_mask & 4)
          os << "        rec2[at] = "
             << (s.st[i].has_point ? ("pv_" + std::to_string(i))
                                   : ("init0[(size_t)b * SM_S + " + std::to_string(i) + "]"))
             << ";\n";
        if (s.rec_mask & 8) {
          if (s.has_tail && dens_slot[i] >= 0)
            os << "        rec3[at] = D_SO(" << dens_slot[i] << ", SM_TL);\n";
          else
            os << "        rec3[at] = SM_C(0.0);\n";
        }
        if (s.rec_mask & 16) {
          os << "        const size_t str4 = T * cB * (size_t)SM_S;\n";
          if (s.st[i].empty) {
            os << "        for (int k = 0; k < SM_KR; ++k) rec4[at + str4 * (size_t)k] = "
                  "SM_C(0.0);\n";
          } else if (s.st[i].scalar) {
            os << "        rec4[at] = ds_" << i << ";\n"
               << "        for (int k = 1; k < SM_KR; ++k) rec4[at + str4 * (size_t)k] = "
                  "SM_C(0.0);\n";
          } else {
            os << "        for (int k = 0; k < SM_KR; ++k) rec4[at + str4 * (size_t)k] = D_SO("
               << dens_slot[i] << ", k);\n";
          }
        }
        os << "      }\n";
      }
    }
    emit_step_streams(false);
    os << "    }\n";
    os << "  }\n";
    emit_kernel_tail(false);
    os << "#undef D_SO\n"
       << "}\n\n";
  }

  // ============================================================================
  // KERNEL 2: smkov_solve_2d (1 work-group per individual, lanes across k)
  // ============================================================================
  if (active_mode == LaunchMode::Gpu2DCoop) {
    os << "static sm_real sm_wg_sum(__local sm_real* s_red, sm_real val, int lid, int lsz) {\n"
       << "  s_red[lid] = val;\n"
       << "  barrier(CLK_LOCAL_MEM_FENCE);\n"
       << "  for (int off = lsz >> 1; off > 0; off >>= 1) {\n"
       << "    if (lid < off) s_red[lid] += s_red[lid + off];\n"
       << "    barrier(CLK_LOCAL_MEM_FENCE);\n"
       << "  }\n"
       << "  const sm_real res = s_red[0];\n"
       << "  barrier(CLK_LOCAL_MEM_FENCE);\n"
       << "  return res;\n"
       << "}\n\n";

    const std::size_t elem_bytes = (prec == Precision::Float32) ? sizeof(float) : sizeof(double);
    const std::size_t dens_local_need = 2u *
                                        static_cast<std::size_t>(std::max(1, gk.n_dens_states)) *
                                        static_cast<std::size_t>(Wt) * elem_bytes;
    gk.static_local_bytes = static_local_mem_2d_bytes(S, NT, has_dur_tasks, elem_bytes);
    const std::size_t min_red_bytes = std::max<std::size_t>(1u, min_local_sz) *
                                      static_cast<std::size_t>(std::max(1, gk.max_red_channels)) *
                                      elem_bytes;
    const std::size_t dens_cap =
        local_dens_budget_2d_bytes(local_mem_bytes, gk.static_local_bytes, min_red_bytes);
    // Keep density ping-pong in dynamic __local SRAM whenever it fits within
    // device local memory (capped at 20 KiB to preserve >= 2 WG/SM).
    const bool use_local_dens = (gk.n_dens_states > 0 && dens_local_need <= dens_cap);
    emit_kernel_head("smkov_solve_2d", {"dens"}, /*coop=*/true, /*with_stride=*/false);
    if (use_local_dens) {
      gk.local_dens_bytes = dens_local_need;
      os << "  (void)dens;\n"
         << "  __local sm_real s_dens[2 * SM_N_DENS * SM_WT];\n"
         << "  size_t cur_base = 0UL;\n"
         << "  size_t nxt_base = (size_t)SM_N_DENS * (size_t)SM_WT;\n"
         << "#define D_CUR(sl, k) s_dens[cur_base + (size_t)(sl) * (size_t)SM_WT + (size_t)(k)]\n"
         << "#define D_NXT(sl, k) s_dens[nxt_base + (size_t)(sl) * (size_t)SM_WT + (size_t)(k)]\n";
    } else {
      os << "  const size_t half_sz = cB * (size_t)SM_N_DENS * (size_t)SM_WT;\n"
         << "  const size_t ind_off = (size_t)lb * (size_t)SM_N_DENS * (size_t)SM_WT;\n"
         << "  size_t cur_base = ind_off;\n"
         << "  size_t nxt_base = half_sz + ind_off;\n"
         << "#define D_CUR(sl, k) dens[cur_base + (size_t)(sl) * (size_t)SM_WT + (size_t)(k)]\n"
         << "#define D_NXT(sl, k) dens[nxt_base + (size_t)(sl) * (size_t)SM_WT + (size_t)(k)]\n";
    }
    const char* dens_fence =
        use_local_dens ? "CLK_LOCAL_MEM_FENCE" : "CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE";

    os << "  __local sm_real s_last_cell;\n"
       << "  __local int s_act_hi[SM_S], s_act_tail[SM_S];\n";
    if (has_dur_tasks)
      os << "  __local sm_real s_dur_mass[" << NT << "]; __local int s_dur_on[" << NT << "];\n";

    emit_individual_init([&](int sl, int i) {
      os << "  for (int k = lid; k < SM_WT; k += lsz) { D_CUR(" << sl << ", k) = SM_C(0.0); D_NXT("
         << sl << ", k) = SM_C(0.0); }\n";
      os << "  if (lid == 0) { s_act_hi[" << i << "] = 0; s_act_tail[" << i << "] = 0; }\n";
    });
    os << "  barrier(" << dens_fence << ");\n";
    emit_initial_records(true);

    os << "  for (int n = 0; n < n_stop; ++n) {\n";
    emit_step_locals(true, false);

    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      emit_point_hazards(i, true);
      if (sd.empty)
        continue;

      if (sd.scalar) {
        emit_scalar_state(i, true);
        continue;
      }

      const int sl = dens_slot[i];
      detail::HoistScope hoist2d;
      std::ostringstream loop_os;
      if (s.has_tail) {
        loop_os << "        sm_real tail_cell = SM_C(0.0);\n"
                << "        if (lid == 0 && tnz_s) {\n";
        emit_density_cell(loop_os, i, sl, hoist2d, /*coop=*/true, /*tail=*/true);
        loop_os << "        }\n";
      }
      loop_os << "        for (int k = lid; k < hi_s; k += lsz) {\n";
      emit_density_cell(loop_os, i, sl, hoist2d, /*coop=*/true, /*tail=*/false);
      if (Wt == 1) {
        loop_os << "          D_NXT(" << sl << ", 0) = sur;\n";
      } else {
        loop_os << "          if (k < SM_WT - 2) D_NXT(" << sl << ", k + 1) = sur;\n"
                << "          else if (k == SM_WT - 2) D_NXT(" << sl << ", SM_WT - 1) = sur;\n"
                << "          else if (k == SM_WT - 1) s_last_cell = sur;\n";
      }
      loop_os << "        }\n"
              << "        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);\n";
      if (Wt >= 2) {
        loop_os << "        if (lid == 0) {\n";
        if (s.has_tail) {
          loop_os << "          if (hi_s >= SM_WT - 1) D_NXT(" << sl
                  << ", SM_WT - 1) += tail_cell;\n"
                  << "          else D_NXT(" << sl << ", SM_TL) = tail_cell;\n";
        } else {
          loop_os << "          if (hi_s == SM_WT) D_NXT(" << sl
                  << ", SM_WT - 1) += s_last_cell;\n";
        }
        loop_os << "        }\n";
      }

      // Collect all reduction channels for state i and reduce in batches of gk.max_red_channels.
      std::vector<std::pair<std::string, std::string>> red_vars;
      for (int e : sd.exits) {
        red_vars.emplace_back("p_ex_" + std::to_string(e), "exit_sum_" + std::to_string(e));
      }
      for (int ti : state_tasks[i]) {
        if (s.tasks[ti].kind != smkov::engine::DURATION) {
          red_vars.emplace_back("p_tc_" + std::to_string(ti), "task_c_" + std::to_string(ti));
        }
      }
      const int n_red = static_cast<int>(red_vars.size());
      const int batch_cap = std::max(1, gk.max_red_channels);
      for (int r0 = 0; r0 < n_red; r0 += batch_cap) {
        const int r_cnt = std::min(batch_cap, n_red - r0);
        for (int c = 0; c < r_cnt; ++c) {
          loop_os << "        s_red[" << c << " * lsz + lid] = " << red_vars[r0 + c].first << ";\n";
        }
        loop_os << "        barrier(CLK_LOCAL_MEM_FENCE);\n"
                << "        for (int off = lsz >> 1; off > 0; off >>= 1) {\n"
                << "          if (lid < off) {\n";
        for (int c = 0; c < r_cnt; ++c) {
          loop_os << "            s_red[" << c << " * lsz + lid] += s_red[" << c
                  << " * lsz + lid + off];\n";
        }
        loop_os << "          }\n"
                << "          barrier(CLK_LOCAL_MEM_FENCE);\n"
                << "        }\n"
                << "        if (lid == 0) {\n";
        for (int c = 0; c < r_cnt; ++c) {
          loop_os << "          " << red_vars[r0 + c].second << " = s_red[" << c << " * lsz];\n";
        }
        loop_os << "        }\n";
        if (r0 + r_cnt < n_red || gk.n_dens_states > 1) {
          loop_os << "        barrier(CLK_LOCAL_MEM_FENCE);\n";
        }
      }
      for (int ti : state_tasks[i]) {
        if (s.tasks[ti].kind == smkov::engine::DURATION) {
          loop_os << "        if (lid == 0) { dur_mass_" << ti << " = s_dur_mass[" << ti
                  << "]; dur_on_" << ti << " = s_dur_on[" << ti << "]; }\n";
        }
      }

      os << "    {\n"
         << "      const int hi_s = s_act_hi[" << i << "];\n"
         << "      const int tnz_s = "
         << (s.has_tail ? ("s_act_tail[" + std::to_string(i) + "]") : "0") << ";\n"
         << "      if (hi_s == 0 && !tnz_s) {\n";
      if (!sd.exits.empty()) {
        os << "        if (lid == 0) {\n";
        emit_hazards_at_zero(i, "          ");
        os << "        }\n";
      }
      os << "      } else {\n";
      for (int e : sd.exits)
        os << "        sm_real p_ex_" << e << " = SM_C(0.0);\n";
      for (int ti : state_tasks[i]) {
        const auto& tk = s.tasks[ti];
        if (tk.kind != smkov::engine::DURATION)
          os << "        sm_real p_tc_" << ti << " = SM_C(0.0);\n";
        if (tk.kind == smkov::engine::SCHEDULED) {
          os << "        const int ev_on_" << ti << " = (ints[meta[" << gk.packed.ev_meta_id[ti]
             << "] + (size_t)b] == n);\n";
        } else if (tk.kind == smkov::engine::DURATION) {
          os << "        const int dc_" << ti << " = ints[meta[" << gk.packed.dur_cell_meta_id[ti]
             << "] + (size_t)b];\n";
        }
      }
      os << hoist2d.decls.str();
      if (!sd.exits.empty() && s.has_tail) {
        os << "        if (lid == 0 && hi_s == 0) {\n";
        emit_hazards_at_zero(i, "          ");
        os << "        }\n";
      }
      os << loop_os.str();
      os << "      }\n"
         << "    }\n";
    }

    os << "    if (lid == 0) {\n";
    emit_scalar_phase234(os, "      ", false);
    for (int i = 0; i < S; ++i) {
      if (dens_slot[i] < 0)
        continue;
      if (Wt == 1) {
        os << "      D_NXT(" << dens_slot[i] << ", 0) += next0_" << i << " + next1_" << i << ";\n"
           << "      s_act_hi[" << i << "] = (D_NXT(" << dens_slot[i]
           << ", 0) != SM_C(0.0)) ? 1 : 0;\n";
      } else {
        os << "      D_NXT(" << dens_slot[i] << ", 0) = next0_" << i << ";\n"
           << "      D_NXT(" << dens_slot[i] << ", 1) += next1_" << i << ";\n"
           << "      {\n"
           << "        int nhi = (s_act_hi[" << i << "] > 0) ? (s_act_hi[" << i << "] + 1) : 0;\n"
           << "        if (nhi > SM_KR) nhi = SM_KR;\n"
           << "        if (next0_" << i << " != SM_C(0.0) && nhi < 1) nhi = 1;\n"
           << "        if (next1_" << i << " != SM_C(0.0) && SM_KR >= 2 && nhi < 2) nhi = 2;\n"
           << "        s_act_hi[" << i << "] = nhi;\n";
        if (s.has_tail) {
          os << "        s_act_tail[" << i << "] = (D_NXT(" << dens_slot[i]
             << ", SM_TL) != SM_C(0.0)) ? 1 : 0;\n";
        }
        os << "      }\n";
      }
    }
    os << "    }\n"
       << "    barrier(" << dens_fence << ");\n"
       << "    { const size_t tmp_b = cur_base; cur_base = nxt_base; nxt_base = tmp_b; }\n";

    os << "    if ((n + 1) % rec_every == 0) {\n"
       << "      const int r = (n + 1) / rec_every;\n";
    if (s.rec_mask != 0) {
      for (int i = 0; i < S; ++i) {
        os << "      { const size_t at = (size_t)r + T * ((size_t)lb + cB * " << i << "UL);\n";
        if (s.rec_mask & 3) {
          if (s.st[i].empty) {
            os << "        const sm_real v = SM_C(0.0);\n";
          } else if (s.st[i].scalar) {
            os << "        const sm_real v = ds_" << i << ";\n";
          } else {
            os << "        const int hi_rec = s_act_hi[" << i << "];\n"
               << "        sm_real pv_loc = SM_C(0.0);\n"
               << "        for (int k = lid; k < hi_rec; k += lsz) pv_loc += D_CUR(" << dens_slot[i]
               << ", k);\n";
            if (s.has_tail) {
              os << "        if (lid == 0 && s_act_tail[" << i << "]) pv_loc += D_CUR("
                 << dens_slot[i] << ", SM_TL);\n";
            }
            os << "        const sm_real v = sm_wg_sum(s_red, pv_loc, lid, lsz);\n";
          }
          os << "        if (lid == 0) {\n";
          if (s.rec_mask & 2)
            os << "          rec1[at] = v;\n";
          if (s.rec_mask & 1)
            os << "          rec0[at] = "
               << (s.st[i].has_point ? ("v + pv_" + std::to_string(i)) : "v") << ";\n";
          os << "        }\n";
        }
        os << "        if (lid == 0) {\n";
        if (s.rec_mask & 4)
          os << "          rec2[at] = "
             << (s.st[i].has_point ? ("pv_" + std::to_string(i))
                                   : ("init0[(size_t)b * SM_S + " + std::to_string(i) + "]"))
             << ";\n";
        if (s.rec_mask & 8) {
          if (s.has_tail && dens_slot[i] >= 0)
            os << "          rec3[at] = D_CUR(" << dens_slot[i] << ", SM_TL);\n";
          else
            os << "          rec3[at] = SM_C(0.0);\n";
        }
        os << "        }\n";
        if (s.rec_mask & 16) {
          os << "        const size_t str4 = T * cB * (size_t)SM_S;\n";
          if (s.st[i].empty) {
            os << "        for (int k = lid; k < SM_KR; k += lsz) rec4[at + str4 * (size_t)k] = "
                  "SM_C(0.0);\n";
          } else if (s.st[i].scalar) {
            os << "        if (lid == 0) rec4[at] = ds_" << i << ";\n"
               << "        for (int k = lid + 1; k < SM_KR; k += lsz) rec4[at + str4 * (size_t)k] "
                  "= SM_C(0.0);\n";
          } else {
            os << "        for (int k = lid; k < SM_KR; k += lsz) rec4[at + str4 * (size_t)k] = "
                  "D_CUR("
               << dens_slot[i] << ", k);\n";
          }
        }
        os << "      }\n";
      }
    }
    emit_step_streams(true);
    os << "    }\n";
    os << "  }\n";
    emit_kernel_tail(true);
    os << "#undef D_CUR\n#undef D_NXT\n}\n";
  }

  // ============================================================================
  // KERNEL 3: Cohort-Parallel 3-Pass Pipeline (steps -> evolve -> collect)
  // ============================================================================
  if (active_mode == LaunchMode::GpuCohort) {
    // Identify compact stream/terminal view slots that actually receive cohort-state contributions.
    std::vector<bool> is_cohort_task(NT, false);
    for (int i = 0; i < NT; ++i) {
      if (topo.is_cohort[s.tasks[i].state])
        is_cohort_task[i] = true;
    }
    std::vector<bool> is_cohort_att(NA, false);
    for (int a = 0; a < NA; ++a) {
      if (is_cohort_task[s.atts[a].task])
        is_cohort_att[a] = true;
    }
    std::vector<int> stream_to_cslot(std::max(1, s.n_stream), -1);
    std::vector<int> term_to_cslot(std::max(1, s.n_terminal), -1);
    std::vector<int> cslot_to_stream;
    std::vector<int> cslot_to_term;
    for (const auto& vw : s.views) {
      for (std::size_t j = 0; j < vw.sources.size(); ++j) {
        bool has_c = false;
        for (int ai : vw.sources[j]) {
          if (is_cohort_att[ai]) {
            has_c = true;
            break;
          }
        }
        if (!has_c)
          continue;
        const int slot = vw.offset + static_cast<int>(j);
        if (vw.terminal) {
          if (term_to_cslot[slot] < 0) {
            term_to_cslot[slot] = static_cast<int>(cslot_to_term.size());
            cslot_to_term.push_back(slot);
          }
        } else {
          if (stream_to_cslot[slot] < 0) {
            stream_to_cslot[slot] = static_cast<int>(cslot_to_stream.size());
            cslot_to_stream.push_back(slot);
          }
        }
      }
    }
    gk.n_cohort_stream_slots = static_cast<int>(cslot_to_stream.size());
    gk.n_cohort_term_slots = static_cast<int>(cslot_to_term.size());

    os << "#define SM_AT(arr, idx) arr[(size_t)(idx) * (size_t)stride + (size_t)lb]\n\n";

    // ---- Pass 1: smkov_cohort_steps (upstream + point masses + k=0 inflow) ----
    emit_kernel_head("smkov_cohort_steps", {"next0_buf", "next1_buf"}, /*coop=*/false,
                     /*with_stride=*/true);
    emit_individual_init([&](int, int) {});
    emit_initial_records(false);

    os << "  for (int n = 0; n < n_stop; ++n) {\n";
    emit_step_locals(false, true);

    for (int i = 0; i < S; ++i) {
      const auto& sd = s.st[i];
      emit_point_hazards(i, false);
      if (sd.empty)
        continue;

      if (topo.is_cohort[i]) {
        // Only need k = 0 hazards here to compute inflow survival & same-step chaining.
        if (!sd.exits.empty()) {
          os << "    {\n";
          emit_hazards_at_zero(i, "      ", /*accumulate_in_place=*/true);
          os << "    }\n";
        }
        continue;
      }

      if (sd.scalar && topo.is_upstream[i])
        emit_scalar_state(i, false);
    }

    emit_scalar_phase234(os, "    ", true);

    for (int i = 0; i < S; ++i) {
      if (!topo.is_cohort[i])
        continue;
      const int cs = topo.cohort_slot[i];
      os << "    SM_AT(next0_buf, (size_t)" << cs << " * (size_t)N + (size_t)n) = next0_" << i
         << ";\n"
         << "    SM_AT(next1_buf, (size_t)" << cs << " * (size_t)N + (size_t)n) = next1_" << i
         << ";\n";
    }

    os << "    if ((n + 1) % rec_every == 0) {\n"
       << "      const int r = (n + 1) / rec_every;\n";
    if (s.rec_mask != 0) {
      for (int i = 0; i < S; ++i) {
        os << "      { const size_t at = (size_t)r + T * ((size_t)lb + cB * " << i << "UL);\n";
        if (s.rec_mask & 3) {
          if (s.st[i].empty || topo.is_cohort[i]) {
            os << "        const sm_real v = SM_C(0.0);\n";
          } else {
            os << "        const sm_real v = ds_" << i << ";\n";
          }
          if (s.rec_mask & 2)
            os << "        rec1[at] = v;\n";
          if (s.rec_mask & 1)
            os << "        rec0[at] = "
               << (s.st[i].has_point ? ("v + pv_" + std::to_string(i)) : "v") << ";\n";
        }
        if (s.rec_mask & 4)
          os << "        rec2[at] = "
             << (s.st[i].has_point ? ("pv_" + std::to_string(i))
                                   : ("init0[(size_t)b * SM_S + " + std::to_string(i) + "]"))
             << ";\n";
        if (s.rec_mask & 8)
          os << "        rec3[at] = SM_C(0.0);\n";
        if (s.rec_mask & 16) {
          os << "        const size_t str4 = T * cB * (size_t)SM_S;\n";
          if (s.st[i].scalar) {
            os << "        rec4[at] = ds_" << i << ";\n"
               << "        for (int k = 1; k < SM_KR; ++k) rec4[at + str4 * (size_t)k] = "
                  "SM_C(0.0);\n";
          } else {
            os << "        for (int k = 0; k < SM_KR; ++k) rec4[at + str4 * (size_t)k] = "
                  "SM_C(0.0);\n";
          }
        }
        os << "      }\n";
      }
    }
    emit_step_streams(false);
    os << "    }\n";
    os << "  }\n";
    emit_kernel_tail(false);
    os << "}\n\n";

    // ---- Pass 2: smkov_cohort_evolve (1 work-item per (individual, entry cohort)) ----
    os << "__kernel void smkov_cohort_evolve(\n"
       << "    __global const sm_real* restrict tables,\n"
       << "    __global const int* restrict ints,\n"
       << "    __constant ulong* meta,\n"
       << "    __global const sm_real* next0_buf,\n"
       << "    __global const sm_real* next1_buf,\n"
       << "    __global sm_real* c_mass,\n"
       << "    __global sm_real* c_down,\n"
       << "    __global sm_real* c_strm,\n"
       << "    __global sm_real* c_term,\n"
       << "    const int b0, const int chunk_B, const int stride, const int N, const int "
          "rec_every, const sm_real h) {\n"
       << "  (void)meta;\n"
       << "  const size_t gid = get_global_id(0);\n"
       << "  const int j = (int)(gid / (size_t)stride);\n"
       << "  const int lb = (int)(gid % (size_t)stride);\n"
       << "  if (lb >= chunk_B || j >= N) return;\n"
       << "  const int b = b0 + lb;\n"
       << "  const int n_stop = "
       << (gk.packed.has_stop_step
               ? ("ints[meta[" + std::to_string(gk.packed.stop_step_meta_id) + "] + (size_t)b]")
               : "N")
       << ";\n"
       << "  if (j >= n_stop) return;\n"
       << "  const int R = 1 + (N - 1) / rec_every;\n"
       << "  const int r_full = n_stop / rec_every;\n";

    for (int i = 0; i < S; ++i) {
      if (!topo.is_cohort[i])
        continue;
      const int cs = topo.cohort_slot[i];
      os << "  sm_real v_" << cs << " = (j >= 1) ? SM_AT(next0_buf, (size_t)" << cs
         << " * (size_t)N + (size_t)(j - 1)) : SM_C(0.0);\n";
    }
    for (int d = 0; d < topo.n_down; ++d)
      os << "  sm_real acc_down_" << d << " = SM_C(0.0);\n";
    for (int sc = 0; sc < gk.n_cohort_stream_slots; ++sc)
      os << "  sm_real acc_strm_" << sc << " = SM_C(0.0);\n";
    for (int tc = 0; tc < gk.n_cohort_term_slots; ++tc)
      os << "  sm_real acc_term_" << tc << " = SM_C(0.0);\n";
    for (int ti = 0; ti < NT; ++ti) {
      if (!is_cohort_task[ti])
        continue;
      const auto& tk = s.tasks[ti];
      if (tk.kind == smkov::engine::SCHEDULED) {
        os << "  const int ev_step_" << ti << " = ints[meta[" << gk.packed.ev_meta_id[ti]
           << "] + (size_t)b];\n";
      } else if (tk.kind == smkov::engine::DURATION) {
        os << "  const int dc_" << ti << " = ints[meta[" << gk.packed.dur_cell_meta_id[ti]
           << "] + (size_t)b];\n";
      }
    }

    auto emit_cohort_step = [&](const char* ind, const char* n_var, const char* k_expr,
                                const char* check_dur_expr, bool is_first_step, bool accum_stream) {
      os << ind << "{\n";
      for (int ti = 0; ti < NT; ++ti) {
        if (is_cohort_task[ti])
          os << ind << "  sm_real tc_" << ti << " = SM_C(0.0);\n";
      }
      for (int i = 0; i < S; ++i) {
        if (!topo.is_cohort[i])
          continue;
        const int cs = topo.cohort_slot[i];
        const auto& sd = s.st[i];
        os << ind << "  {\n" << ind << "    const sm_real d = v_" << cs << ";\n";
        const std::string c_ind = std::string(ind) + "    ";
        const detail::FactorOverrides group_overrides =
            emit_state_ir_groups(os, i, c_ind.c_str(), n_var, k_expr);
        const detail::FactorOverrides* ov = group_overrides.empty() ? nullptr : &group_overrides;
        if (!sd.exits.empty()) {
          os << ind << "    sm_real tot = SM_C(0.0), em = SM_C(0.0), tf = SM_C(1.0);\n";
          for (int e : sd.exits) {
            os << ind << "    const sm_real dh_" << e << " = sm_clip(h * "
               << detail::emit_expr(s.exits[e].grid, gk.packed, "b", n_var, k_expr, ov) << ");\n"
               << ind << "    tot += dh_" << e << ";\n";
          }
          os << ind << "    sm_survival_one(tot, &em, &tf);\n";
          for (int e : sd.exits) {
            const int tgt = s.exits[e].target;
            os << ind << "    const sm_real ex_" << e << " = d * (dh_" << e << " * tf);\n";
            if (topo.down_slot[tgt] >= 0 && (s.rec_mask & (1 | 2 | 16))) {
              os << ind << "    acc_down_" << topo.down_slot[tgt] << " += ex_" << e << ";\n";
            }
          }
        }
        if (state_needs_mf[i])
          os << ind << "    const sm_real mf = sm_half_survival(tot, em);\n";
        for (int ti : state_tasks[i]) {
          const auto& tk = s.tasks[ti];
          if (tk.kind == smkov::engine::STATE_RATE) {
            os << ind << "    tc_" << ti << " = h * " << (sd.exits.empty() ? "d" : "(d * mf)")
               << " * " << detail::emit_expr(tk.grid, gk.packed, "b", n_var, k_expr, ov) << ";\n";
          } else if (tk.kind == smkov::engine::TRANSITION_LUMP) {
            os << ind << "    tc_" << ti << " = ex_" << tk.exit << " * "
               << detail::emit_expr(tk.grid, gk.packed, "b", n_var, k_expr, ov) << ";\n";
          } else if (tk.kind == smkov::engine::SCHEDULED) {
            os << ind << "    if (ev_step_" << ti << " == " << n_var << ") tc_" << ti << " = d * "
               << detail::emit_expr(tk.grid, gk.packed, "b", n_var, k_expr) << ";\n";
          } else if (tk.kind == smkov::engine::DURATION) {
            os << ind << "    if ((" << check_dur_expr << ") && (" << k_expr << ") == dc_" << ti
               << ") tc_" << ti << " = d * "
               << detail::emit_expr(tk.value, gk.packed, "b", n_var, "0") << ";\n";
          }
        }
        os << ind << "    v_" << cs << " = " << (sd.exits.empty() ? "d" : "sm_survive_em(d, em)");
        if (is_first_step) {
          os << " + SM_AT(next1_buf, (size_t)" << cs << " * (size_t)N + (size_t)j)";
        }
        os << ";\n";
        os << ind << "  }\n";
      }

      if (gk.n_cohort_stream_slots > 0 || gk.n_cohort_term_slots > 0) {
        for (int a = 0; a < NA; ++a) {
          if (!is_cohort_att[a])
            continue;
          const auto& att = s.atts[a];
          os << ind << "  const sm_real ac_" << a << " = tc_" << att.task;
          if (att.weight.present())
            os << " * " << detail::emit_expr(att.weight, gk.packed, "b", n_var, "0");
          os << ";\n";
        }
        for (const auto& vw : s.views) {
          if (!vw.terminal && !accum_stream)
            continue;
          bool vw_has_c = false;
          for (std::size_t jj = 0; jj < vw.sources.size(); ++jj) {
            const int slot = vw.offset + static_cast<int>(jj);
            if ((vw.terminal ? term_to_cslot[slot] : stream_to_cslot[slot]) >= 0) {
              vw_has_c = true;
              break;
            }
          }
          if (!vw_has_c)
            continue;
          os << ind << "  {\n"
             << ind << "    const sm_real wm = "
             << (vw.w_mid.present() ? detail::emit_expr(vw.w_mid, gk.packed, "b", n_var, "0")
                                    : std::string("SM_C(1.0)"))
             << ";\n"
             << ind << "    const sm_real wl = "
             << (vw.w_left.present() ? detail::emit_expr(vw.w_left, gk.packed, "b", n_var, "0")
                                     : std::string("SM_C(1.0)"))
             << ";\n";
          std::size_t coeff_cursor =
              gk.packed.view_coeffs_offset + static_cast<std::size_t>(vw.coeff_offset);
          for (std::size_t jj = 0; jj < vw.sources.size(); ++jj) {
            const int slot = vw.offset + static_cast<int>(jj);
            const int cslot = vw.terminal ? term_to_cslot[slot] : stream_to_cslot[slot];
            if (cslot < 0) {
              if (vw.has_coeffs) {
                coeff_cursor += vw.sources[jj].size();
              }
              continue;
            }
            os << ind << "    { sm_real mid = SM_C(0.0), ev = SM_C(0.0);";
            for (std::size_t kk = 0; kk < vw.sources[jj].size(); ++kk) {
              const int ai = vw.sources[jj][kk];
              const std::size_t cidx = vw.has_coeffs ? coeff_cursor++ : 0u;
              if (!is_cohort_att[ai])
                continue;
              emit_view_term(os, s.atts[ai].event ? "ev" : "mid", "ac_", ai, vw.has_coeffs, cidx);
            }
            if (vw.terminal) {
              os << " acc_term_" << cslot << " += mid * wm + ev * wl; }\n";
            } else {
              os << " acc_strm_" << cslot << " += mid * wm + ev * wl; }\n";
            }
          }
          os << ind << "  }\n";
        }
      }
      os << ind << "}\n";
    };

    // First step of cohort j: n = j, k = 0 (always a regular cell, check_dur = 1).
    emit_cohort_step("  ", "j", "0", "1", true, true);
    os << "  int n = j + 1;\n"
       << "  const int r0 = j / rec_every;\n"
       << "  for (int r = r0; r < r_full; ++r) {\n"
       << "    const int end = (r + 1) * rec_every;\n"
       << "    for (; n < end; ++n) {\n"
       << "      const int age_k = n - j;\n"
       << "      const int k = (age_k < SM_WT - 1) ? age_k : (SM_WT - 1);\n";
    emit_cohort_step("      ", "n", "k", "(!SM_HAS_TAIL || age_k < SM_KR)", false, true);
    os << "    }\n";
    if (s.rec_mask & (1 | 2 | 8 | 16)) {
      for (int cs = 0; cs < topo.n_cohort; ++cs) {
        os << "    SM_AT(c_mass, ((size_t)" << cs
           << " * (size_t)R + (size_t)r) * (size_t)N + (size_t)j) = v_" << cs << ";\n";
      }
    }
    if ((s.rec_mask & (1 | 2 | 16)) && topo.n_down > 0) {
      for (int ds = 0; ds < topo.n_down; ++ds) {
        // Store cumulative downstream exits from cohort j through interval r so
        // Pass 3 reduces every (lb, r) independently with zero r-to-r dependency.
        os << "    SM_AT(c_down, ((size_t)" << ds
           << " * (size_t)R + (size_t)r) * (size_t)N + (size_t)j) = acc_down_" << ds << ";\n";
      }
    }
    for (int sc = 0; sc < gk.n_cohort_stream_slots; ++sc) {
      os << "    SM_AT(c_strm, ((size_t)" << sc
         << " * (size_t)R + (size_t)r) * (size_t)N + (size_t)j) = acc_strm_" << sc << "; acc_strm_"
         << sc << " = SM_C(0.0);\n";
    }
    os << "  }\n";
    if (gk.n_cohort_stream_slots > 0 || gk.n_cohort_term_slots > 0) {
      // Partial final recording interval when n_stop is not divisible by rec_every.
      os << "  if ((n_stop % rec_every) != 0) {\n"
         << "    for (; n < n_stop; ++n) {\n"
         << "      const int age_k = n - j;\n"
         << "      const int k = (age_k < SM_WT - 1) ? age_k : (SM_WT - 1);\n";
      emit_cohort_step("      ", "n", "k", "(!SM_HAS_TAIL || age_k < SM_KR)", false,
                       gk.n_cohort_stream_slots > 0);
      os << "    }\n";
      for (int sc = 0; sc < gk.n_cohort_stream_slots; ++sc) {
        os << "    SM_AT(c_strm, ((size_t)" << sc
           << " * (size_t)R + (size_t)r_full) * (size_t)N + (size_t)j) = acc_strm_" << sc << ";\n";
      }
      os << "  }\n";
    }
    if (gk.n_cohort_term_slots > 0) {
      for (int tc = 0; tc < gk.n_cohort_term_slots; ++tc) {
        os << "  SM_AT(c_term, (size_t)" << tc << " * (size_t)N + (size_t)j) = acc_term_" << tc
           << ";\n";
      }
    }
    os << "}\n\n";

    // ---- Pass 3: smkov_cohort_collect (parallel over (lb, r)) ----
    os << "__kernel void smkov_cohort_collect(\n"
       << "    __global const int* restrict ints,\n"
       << "    __constant ulong* meta,\n"
       << "    __global const sm_real* next0_buf,\n"
       << "    __global const sm_real* c_mass,\n"
       << "    __global const sm_real* c_down,\n"
       << "    __global const sm_real* c_strm,\n"
       << "    __global const sm_real* c_term,\n"
       << "    __global sm_real* rec0,\n"
       << "    __global sm_real* rec1,\n"
       << "    __global sm_real* rec2,\n"
       << "    __global sm_real* rec3,\n"
       << "    __global sm_real* rec4,\n"
       << "    __global sm_real* stream_rec,\n"
       << "    __global sm_real* terminal_out,\n"
       << "    const int b0, const int chunk_B, const int stride, const int N, const int "
          "rec_every) {\n"
       << "  (void)meta;\n"
       << "  const size_t gid = get_global_id(0);\n"
       << "  const int lb = (int)(gid % (size_t)stride);\n"
       << "  const int r = (int)(gid / (size_t)stride);\n"
       << "  const int R = 1 + (N - 1) / rec_every;\n"
       << "  if (lb >= chunk_B || r >= R) return;\n"
       << "  const int b = b0 + lb;\n"
       << "  (void)ints; (void)b;\n"
       << "  const int n_stop = "
       << (gk.packed.has_stop_step
               ? ("ints[meta[" + std::to_string(gk.packed.stop_step_meta_id) + "] + (size_t)b]")
               : "N")
       << ";\n"
       << "  const int r_full = n_stop / rec_every;\n"
       << "  const size_t T = (size_t)R + 1UL;\n"
       << "  const size_t cB = (size_t)chunk_B;\n"
       << "  (void)rec2;\n"
       << "  if (r < r_full) {\n"
       << "    const int upto = (r + 1) * rec_every;\n";
    if (s.rec_mask & (1 | 2 | 8 | 16)) {
      for (int i = 0; i < S; ++i) {
        if (!topo.is_cohort[i])
          continue;
        const int cs = topo.cohort_slot[i];
        os << "    {\n"
           << "      const size_t at = (size_t)(r + 1) + T * ((size_t)lb + cB * " << i << "UL);\n"
           << "      const size_t base = ((size_t)" << cs
           << " * (size_t)R + (size_t)r) * (size_t)N;\n"
           << "      sm_real mass = SM_C(0.0), mass_c = SM_C(0.0);\n";
        if (s.has_tail && (s.rec_mask & 8))
          os << "      sm_real tail_m = SM_C(0.0), tail_c = SM_C(0.0);\n";
        if (s.rec_mask & 16)
          os << "      const size_t str4 = T * cB * (size_t)SM_S;\n";
        os << "      for (int j = 0; j < upto; ++j) {\n"
           << "        const sm_real m = SM_AT(c_mass, base + (size_t)j);\n";
        emit_neumaier_add(os, "        ", "mass", "mass_c", "m", "mt");
        if (s.has_tail && (s.rec_mask & 8)) {
          os << "        if (upto - j >= SM_KR) {\n";
          emit_neumaier_add(os, "          ", "tail_m", "tail_c", "m", "tt");
          os << "        }\n";
        }
        if (s.rec_mask & 16) {
          if (s.has_tail) {
            os << "        if (upto - j < SM_KR) rec4[at + str4 * (size_t)(upto - j)] = m;\n";
          } else {
            os << "        const int dk = (upto - j < SM_KR - 1) ? (upto - j) : (SM_KR - 1);\n"
               << "        rec4[at + str4 * (size_t)dk] += m;\n";
          }
        }
        os << "      }\n"
           << "      const sm_real z0 = SM_AT(next0_buf, (size_t)" << cs
           << " * (size_t)N + (size_t)(upto - 1));\n";
        emit_neumaier_add(os, "      ", "mass", "mass_c", "z0", "mt", /*finish=*/true);
        if (s.has_tail && (s.rec_mask & 8))
          os << "      tail_m += tail_c;\n";
        if (s.rec_mask & 16)
          os << "      rec4[at] = z0;\n";
        if (s.rec_mask & 2)
          os << "      rec1[at] = mass;\n";
        if (s.rec_mask & 1)
          os << "      rec0[at] += mass;\n";
        if (s.rec_mask & 8)
          os << "      rec3[at] = " << (s.has_tail ? "tail_m" : "SM_C(0.0)") << ";\n";
        os << "    }\n";
      }
    }
    if ((s.rec_mask & (1 | 2 | 16)) && topo.n_down > 0) {
      for (int i = 0; i < S; ++i) {
        if (!topo.is_downstream[i])
          continue;
        const int ds = topo.down_slot[i];
        os << "    {\n"
           << "      const size_t at = (size_t)(r + 1) + T * ((size_t)lb + cB * " << i << "UL);\n"
           << "      const size_t base = ((size_t)" << ds
           << " * (size_t)R + (size_t)r) * (size_t)N;\n"
           << "      sm_real gone = SM_C(0.0), gone_c = SM_C(0.0);\n"
           << "      for (int j = 0; j < upto; ++j) {\n"
           << "        const sm_real v = SM_AT(c_down, base + (size_t)j);\n";
        emit_neumaier_add(os, "        ", "gone", "gone_c", "v", "gt");
        os << "      }\n"
           << "      const sm_real left_v = gone + gone_c;\n";
        if (s.rec_mask & 1)
          os << "      rec0[at] += left_v;\n";
        if (s.rec_mask & 2)
          os << "      rec1[at] += left_v;\n";
        if (s.rec_mask & 16)
          os << "      rec4[at] += left_v;\n";
        os << "    }\n";
      }
    }
    if (gk.n_cohort_stream_slots > 0) {
      os << "    {\n"
         << "      const size_t soff = ((size_t)lb * (size_t)R + (size_t)r) * "
            "(size_t)SM_N_STREAM;\n";
      for (int sc = 0; sc < gk.n_cohort_stream_slots; ++sc) {
        os << "      { sm_real sv = SM_C(0.0), sc_c = SM_C(0.0); const size_t base = ((size_t)"
           << sc << " * (size_t)R + (size_t)r) * (size_t)N;\n"
           << "        for (int j = 0; j < upto; ++j) {\n"
           << "          const sm_real v = SM_AT(c_strm, base + (size_t)j);\n";
        emit_neumaier_add(os, "          ", "sv", "sc_c", "v", "st");
        os << "        }\n"
           << "        stream_rec[soff + " << cslot_to_stream[sc] << "UL] += sv + sc_c; }\n";
      }
      os << "    }\n";
    }
    os << "  }\n";
    if (gk.n_cohort_stream_slots > 0) {
      os << "  if (r == 0 && (n_stop % rec_every) != 0) {\n"
         << "    const size_t soff = ((size_t)lb * (size_t)R + (size_t)r_full) * "
            "(size_t)SM_N_STREAM;\n";
      for (int sc = 0; sc < gk.n_cohort_stream_slots; ++sc) {
        os << "    { sm_real sv = SM_C(0.0), sc_c = SM_C(0.0); const size_t base = ((size_t)" << sc
           << " * (size_t)R + (size_t)r_full) * (size_t)N;\n"
           << "      for (int j = 0; j < n_stop; ++j) {\n"
           << "        const sm_real v = SM_AT(c_strm, base + (size_t)j);\n";
        emit_neumaier_add(os, "        ", "sv", "sc_c", "v", "st");
        os << "      }\n"
           << "      stream_rec[soff + " << cslot_to_stream[sc] << "UL] += sv + sc_c; }\n";
      }
      os << "  }\n";
    }
    if (gk.n_cohort_term_slots > 0) {
      os << "  if (r == 0) {\n"
         << "    const size_t toff = (size_t)lb * (size_t)SM_N_TERM;\n";
      for (int tc = 0; tc < gk.n_cohort_term_slots; ++tc) {
        os << "    { sm_real tv = SM_C(0.0), tc_c = SM_C(0.0); const size_t base = (size_t)" << tc
           << " * (size_t)N;\n"
           << "      for (int j = 0; j < n_stop; ++j) {\n"
           << "        const sm_real v = SM_AT(c_term, base + (size_t)j);\n";
        emit_neumaier_add(os, "        ", "tv", "tc_c", "v", "tt");
        os << "      }\n"
           << "      terminal_out[toff + " << cslot_to_term[tc] << "UL] += tv + tc_c; }\n";
      }
      os << "  }\n";
    }
    os << "}\n#undef SM_AT\n";
  }

  gk.source = os.str();
  gk.source_hash = detail::fnv1a_64(gk.source);
  return gk;
}

}  // namespace detail

inline GeneratedKernel generate_opencl_kernel(const smkov::Solver& s, LaunchMode requested_mode,
                                              Precision prec = Precision::Float64,
                                              const IrRegistry* reg = &global_ir_registry(),
                                              std::size_t local_mem_bytes = 65536u,
                                              std::size_t min_local_sz = 32u) {
  detail::KernelFactorData tables;
  std::string reason;
  if (!detail::collect_kernel_factors(s, reg, tables, reason))
    smkov::fail("OpenCL kernel generation failed: %s", reason.c_str());
  return detail::generate_opencl_kernel(s, requested_mode, prec, tables, local_mem_bytes,
                                        min_local_sz);
}

}  // namespace gpu
}  // namespace smkov

namespace smkov {
namespace gpu {

inline GeneratedKernel generate_opencl_kernel(const smkov::Solver& s, bool emit_2d = false,
                                              const IrRegistry* reg = &global_ir_registry()) {
  return generate_opencl_kernel(s, emit_2d ? LaunchMode::Gpu2DCoop : LaunchMode::Gpu1D,
                                Precision::Float64, reg);
}

// Register a host-specialized XGBoost row function pointer so the OpenCL GPU
// backend recognizes its packed forest parameter block.
inline void register_xgboost_fn(smkov::sm_row_fn fn) {
  detail::register_xgboost_fn(fn);
}

}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_KERNEL_SOURCE_H
