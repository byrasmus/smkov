// OpenCL C expressions and arithmetic shared by GPU kernels.

#ifndef SMKOV_GPU_DETAIL_KERNEL_EXPR_H
#define SMKOV_GPU_DETAIL_KERNEL_EXPR_H

#include <smkov/cpu/kernel.h>

#include <cstdio>

#include <smkov/gpu/kernel_pack.h>

namespace smkov {
namespace gpu {
namespace detail {

inline std::string emit_coord(const smkov::engine::Coord& c, const PackedModelData& pd,
                              const char* b_var, const char* n_var, const char* k_var) {
  const std::size_t id = pd.factor_meta_id.at(SoaTableKey{c.p, c.sb, c.sn, c.sk});
  std::ostringstream os;
  os << "tables[meta[" << id << "]";
  if (c.sb == 1)
    os << " + (size_t)(" << b_var << ")";
  else if (c.sb != 0)
    os << " + (size_t)(" << b_var << ") * meta[" << (id + 1u) << "]";
  if (c.sn == 1)
    os << " + (size_t)(" << n_var << ")";
  else if (c.sn != 0)
    os << " + (size_t)(" << n_var << ") * meta[" << (id + 2u) << "]";
  if (c.sk == 1)
    os << " + (size_t)(" << k_var << ")";
  else if (c.sk != 0)
    os << " + (size_t)(" << k_var << ") * meta[" << (id + 3u) << "]";
  os << "]";
  return os.str();
}

inline std::string emit_factor(const smkov::engine::Factor& f, const PackedModelData& pd,
                               const char* b_var, const char* n_var, const char* k_var) {
  if (f.fn != nullptr) {
    std::ostringstream os;
    if (is_xgboost_forest_fn(f.fn)) {
      const std::size_t xp_id = pd.xgb_par_meta_id.at(f.par);
      const std::size_t xx_id = pd.xgb_x_meta_id.at(f.x);
      os << "sm_xgb_eval_cl(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
         << emit_coord(f.d, pd, b_var, n_var, k_var) << ", ints + meta[" << xx_id << "], (size_t)("
         << b_var << "), ints + meta[" << xp_id << "])";
      return os.str();
    }
    const std::size_t par_id = pd.table_meta_id.at(f.par);
    if (is_interp_table_fn(f.fn)) {
      const std::size_t x_id = pd.table_meta_id.at(f.x);
      os << "sm_table_eval_cl(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
         << emit_coord(f.d, pd, b_var, n_var, k_var) << ", tables + meta[" << x_id << "]";
      if (f.nx != 0)
        os << " + (size_t)(" << b_var << ") * " << f.nx << "UL";
      os << ", tables + meta[" << par_id << "])";
      return os.str();
    }
    auto it = pd.fn_id.find(IrKey{f.fn, f.par});
    const int fid = (it != pd.fn_id.end()) ? it->second : pd.fn_id.at(IrKey{f.fn, nullptr});
    const std::size_t ir_x_id = pd.ir_x_meta_id.at({f.x, f.nx});
    os << "sm_ir_fn_" << fid << "(" << emit_coord(f.t, pd, b_var, n_var, k_var) << ", "
       << emit_coord(f.d, pd, b_var, n_var, k_var) << ", tables + meta[" << ir_x_id << "]";
    if (f.nx != 0) {
      os << " + (size_t)(" << b_var << ") * meta[" << (ir_x_id + 1u) << "]";
    }
    os << ", (int)meta[" << (ir_x_id + 2u) << "], tables + meta[" << par_id << "])";
    return os.str();
  }
  const std::size_t id = pd.factor_meta_id.at(SoaTableKey{f.p, f.sb, f.sn, f.sk});
  // Only non-B-varying tables (f.sb == 0) have invariant unit sn/sk strides;
  // B-varying tables may be transposed to SoA where sn_soa = B and sk_soa = B * N.
  const bool fixed_layout = (f.sb == 0);
  std::ostringstream os;
  os << "tables[meta[" << id << "]";
  if (f.sb == 1)
    os << " + (size_t)(" << b_var << ")";
  else if (f.sb != 0)
    os << " + (size_t)(" << b_var << ") * meta[" << (id + 1u) << "]";
  if (fixed_layout && f.sn == 1)
    os << " + (size_t)(" << n_var << ")";
  else if (f.sn != 0)
    os << " + (size_t)(" << n_var << ") * meta[" << (id + 2u) << "]";
  if (fixed_layout && f.sk == 1)
    os << " + (size_t)(" << k_var << ")";
  else if (f.sk != 0)
    os << " + (size_t)(" << k_var << ") * meta[" << (id + 3u) << "]";
  os << "]";
  return os.str();
}

inline bool factor_varies_k(const smkov::engine::Factor& f) {
  if (f.fn != nullptr) {
    return f.d.sk != 0 || f.t.sk != 0;
  }
  return f.sk != 0;
}

// Deduplicated hoisting of k-invariant factors out of inner duration loops.
struct HoistScope {
  std::map<std::string, std::string> vars;
  std::ostringstream decls;
  int next_id = 0;

  std::string hoist(const std::string& expr_str, const char* ind) {
    auto it = vars.find(expr_str);
    if (it != vars.end())
      return it->second;
    const std::string name = "hv_" + std::to_string(next_id++);
    vars.emplace(expr_str, name);
    decls << ind << "const sm_real " << name << " = " << expr_str << ";\n";
    return name;
  }
};

inline std::string emit_expr_hoisted(const smkov::engine::Expr& e, const PackedModelData& pd,
                                     const char* b_var, const char* n_var, const char* k_var,
                                     HoistScope& scope, const char* ind) {
  if (e.terms.empty())
    return "SM_C(0.0)";
  std::ostringstream os;
  os << "(";
  for (std::size_t ti = 0; ti < e.terms.size(); ++ti) {
    if (ti > 0)
      os << " + ";
    const auto& term = e.terms[ti];
    os << "(";
    for (std::size_t fi = 0; fi < term.size(); ++fi) {
      if (fi > 0)
        os << " * ";
      if (!factor_varies_k(term[fi])) {
        const std::string raw = emit_factor(term[fi], pd, b_var, n_var, "0");
        os << scope.hoist(raw, ind);
      } else {
        os << emit_factor(term[fi], pd, b_var, n_var, k_var);
      }
    }
    os << ")";
  }
  os << ")";
  return os.str();
}

inline std::string emit_expr(const smkov::engine::Expr& e, const PackedModelData& pd,
                             const char* b_var, const char* n_var, const char* k_var) {
  if (e.terms.empty())
    return "SM_C(0.0)";
  std::ostringstream os;
  os << "(";
  for (std::size_t ti = 0; ti < e.terms.size(); ++ti) {
    if (ti > 0)
      os << " + ";
    const auto& term = e.terms[ti];
    os << "(";
    for (std::size_t fi = 0; fi < term.size(); ++fi) {
      if (fi > 0)
        os << " * ";
      os << emit_factor(term[fi], pd, b_var, n_var, k_var);
    }
    os << ")";
  }
  os << ")";
  return os.str();
}

inline std::string math_preamble(Precision prec) {
  std::string out;
  if (prec == Precision::Float64 || prec == Precision::Mixed) {
    out +=
        "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
        "typedef double sm_real;\n"
        "#define SM_C(x) (x)\n";
    if (prec == Precision::Mixed) {
      out +=
          "#define SM_EVAL_IS_F32 1\n"
          "typedef float sm_eval;\n"
          "#define SM_EC(x) ((float)(x))\n\n";
    } else {
      out +=
          "typedef double sm_eval;\n"
          "#define SM_EC(x) (x)\n\n";
    }
    out +=
        "static sm_real sm_transfer_poly(sm_real x) {\n"
        "  const sm_real y = -x;\n"
        "  const sm_real y2 = y * y;\n"
        "  const sm_real y4 = y2 * y2;\n"
        "  const sm_real y8 = y4 * y4;\n"
        "  const sm_real p01 = SM_C(1.0) + y * SM_C(0.5);\n"
        "  const sm_real p23 = SM_C(1.0 / 6.0) + y * SM_C(1.0 / 24.0);\n"
        "  const sm_real p45 = SM_C(1.0 / 120.0) + y * SM_C(1.0 / 720.0);\n"
        "  const sm_real p67 = SM_C(1.0 / 5040.0) + y * SM_C(1.0 / 40320.0);\n"
        "  const sm_real p89 = SM_C(1.0 / 362880.0) + y * SM_C(1.0 / 3628800.0);\n"
        "  const sm_real pab = SM_C(1.0 / 39916800.0) + y * SM_C(1.0 / 479001600.0);\n"
        "  const sm_real q0 = p01 + y2 * p23;\n"
        "  const sm_real q1 = p45 + y2 * p67;\n"
        "  const sm_real q2 = p89 + y2 * pab;\n"
        "  return (q0 + y4 * q1) + y8 * q2;\n"
        "}\n\n";
  } else {
    out +=
        "#define SM_REAL_IS_F32 1\n"
        "#define SM_EVAL_IS_F32 1\n"
        "typedef float sm_real;\n"
        "#define SM_C(x) ((float)(x))\n"
        "typedef float sm_eval;\n"
        "#define SM_EC(x) ((float)(x))\n\n"
        "// Degree-5 Estrin polynomial: max truncation error < 8e-10 on [0, 0.125), well below "
        "float32 eps.\n"
        "static sm_real sm_transfer_poly(sm_real x) {\n"
        "  const sm_real y = -x;\n"
        "  const sm_real y2 = y * y;\n"
        "  const sm_real y4 = y2 * y2;\n"
        "  const sm_real p01 = SM_C(1.0) + y * SM_C(0.5);\n"
        "  const sm_real p23 = SM_C(1.0 / 6.0) + y * SM_C(1.0 / 24.0);\n"
        "  const sm_real p45 = SM_C(1.0 / 120.0) + y * SM_C(1.0 / 720.0);\n"
        "  return (p01 + y2 * p23) + y4 * p45;\n"
        "}\n\n";
  }
  char poly_buf[64];
  std::snprintf(poly_buf, sizeof(poly_buf), "%.17g", smkov::scheme::kPolyMax);
  out += std::string("#define SM_POLY_MAX ") + poly_buf + "\n";
  out +=
      "static sm_real sm_clip(sm_real x) { return x < SM_C(0.0) ? SM_C(0.0) : x; }\n\n"
      "static sm_real sm_transfer_factor(sm_real x) {\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) return sm_transfer_poly(x);\n"
      "  return x > SM_C(0.0) ? -expm1(-x) / x : SM_C(1.0);\n"
      "}\n\n"
      "static void sm_survival_one(sm_real x, sm_real* em, sm_real* tf) {\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) {\n"
      "    const sm_real t = sm_transfer_poly(x);\n"
      "    *tf = t;\n"
      "    *em = -x * t;\n"
      "    return;\n"
      "  }\n"
      "  const sm_real e = expm1(-x);\n"
      "  *em = e;\n"
      "  *tf = (x > SM_C(0.0)) ? (-e / x) : SM_C(1.0);\n"
      "}\n\n"
      "static sm_real sm_half_survival(sm_real x, sm_real em) {\n"
      "  if (x >= SM_C(0.0) && x < SM_C(SM_POLY_MAX)) {\n"
      "    const sm_real e = -em;\n"
      "    return (SM_C(1.0) - e) >= SM_C(0.0) ? sqrt(SM_C(1.0) - e) : exp(SM_C(-0.5) * x);\n"
      "  }\n"
      "  return exp(SM_C(-0.5) * x);\n"
      "}\n\n"
      "static sm_real sm_survive_em(sm_real d, sm_real em) {\n"
      "  const sm_real v = d + d * em;\n"
      "  return v > SM_C(0.0) ? v : SM_C(0.0);\n"
      "}\n";
  return out;
}

}  // namespace detail
}  // namespace gpu
}  // namespace smkov

#endif  // SMKOV_GPU_DETAIL_KERNEL_EXPR_H
