#ifndef SMKOV_C_API_H
#define SMKOV_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(SMKOV_C_API_BUILD)
#define SMKOV_C_API __declspec(dllexport)
#elif defined(_WIN32)
#define SMKOV_C_API __declspec(dllimport)
#elif defined(__GNUC__)
#define SMKOV_C_API __attribute__((visibility("default")))
#else
#define SMKOV_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* v1 is a C ABI. Text is NUL-terminated UTF-8. Arrays are pointer/count
 * pairs. An empty array may use NULL. Names and indices are zero-based
 * where applicable. */
typedef struct smkov_v1_model smkov_v1_model;
typedef struct smkov_v1_projection_plan smkov_v1_projection_plan;
typedef struct smkov_v1_result smkov_v1_result;
typedef struct smkov_v1_ir smkov_v1_ir;
typedef struct smkov_v1_compiled_fn smkov_v1_compiled_fn;
typedef struct smkov_v1_bound_fn smkov_v1_bound_fn;
typedef struct smkov_v1_xgboost smkov_v1_xgboost;
typedef struct smkov_v1_device_list smkov_v1_device_list;
typedef struct smkov_v1_glm smkov_v1_glm;

/* Native row-function signatures matching smkov/plugin.h (`sm_row_fn`, `sm_points_fn`). */
typedef void (*smkov_v1_row_fn)(double time, const double* duration, int32_t count,
                                const double* data, const double* params, double* out);
typedef void (*smkov_v1_points_fn)(const double* time, const double* duration, int32_t count,
                                   const double* data, const double* params, double* out);

enum {
  SMKOV_V1_OK = 0,
  SMKOV_V1_ERROR = 1,
  SMKOV_V1_CANCELLED = 2,
  SMKOV_V1_TIME = 1,
  SMKOV_V1_DURATION = 2,
  SMKOV_V1_INDIVIDUAL = 4
};

/* Called on the thread running solve, during tabulation. Return 0 on success.
 * The user pointer must stay alive for every solve that uses the function. */
typedef int32_t (*smkov_v1_eval)(void* user, double time, double duration, int32_t individual,
                                 double* value);
typedef int32_t (*smkov_v1_cancel)(void* user); /* nonzero requests cancellation */

typedef struct {
  double constant; /* used when evaluate is NULL */
  uint32_t axes;   /* bitmask of inputs read by evaluate; durations that no mass can reach
                      yet are not evaluated */
  smkov_v1_eval evaluate;
  void* user;
} smkov_v1_function;

typedef struct {
  const char* from;
  const char* to;
  smkov_v1_function intensity;
} smkov_v1_transition;

typedef struct {
  const double* values;
  size_t count;
} smkov_v1_values;

typedef struct {
  size_t worst;       /* zero-based row with the largest absolute error */
  size_t first_above; /* zero-based row exceeding tolerance, or 0 when above is 0 */
  size_t above;       /* rows above tolerance in both absolute and relative error */
  double max_abs;
  double max_rel;
  double max_combined; /* largest per-row minimum of absolute and relative error */
  double rmse;
} smkov_v1_table_comparison;

/* Compare paired finite predictions on the same points. Use positive infinity for
 * tolerance to compute statistics alone. Relative error uses a denominator of at least
 * 1e-12. On failure, returns SMKOV_V1_ERROR, writes message and leaves out untouched. */
SMKOV_C_API int32_t smkov_v1_compare_table(smkov_v1_values actual, smkov_v1_values reference,
                                           double tolerance, smkov_v1_table_comparison* out,
                                           char* message, size_t message_size);

typedef struct {
  size_t rows;
  const smkov_v1_values* columns; /* each column contains rows observations */
  size_t column_count;            /* excludes the implicit leading intercept */
  int32_t intercept;              /* 0 or 1 */
} smkov_v1_glm_design;

typedef struct {
  const char* family;
  const char* link;
  const char* quasi_variance;   /* NULL uses constant variance */
  const double* variance_power; /* NULL uses the family's default */
  const double* theta;          /* NULL estimates theta for negative binomial */
} smkov_v1_glm_family;

typedef struct {
  smkov_v1_values weights; /* empty gives unit prior weights */
  smkov_v1_values offset;  /* empty gives zero offset */
  int32_t max_iterations;  /* 0 uses 25 */
  double tolerance;        /* 0 uses 1e-8 */
  int32_t threads;         /* 0 uses all available CPU threads */
  double alpha;            /* 0 ridge, 1 lasso */
  double penalty;
  smkov_v1_values penalty_factor; /* one multiplier per coefficient, including intercept */
  int32_t unscaled_penalty;       /* 1 uses the supplied penalty directly */
  const char* device;             /* NULL or "auto", "cpu", "gpu" */
  const int32_t* device_index;    /* NULL selects the strongest compatible GPU */
  int32_t require_device;         /* 1 makes a GPU execution failure an error */
  smkov_v1_cancel cancel;
  void* cancel_user;
} smkov_v1_glm_options;

typedef struct {
  smkov_v1_values coefficients; /* borrowed until free_glm, NaN for aliased columns */
  size_t observations;          /* positive prior weight */
  int32_t rank;
  int32_t iterations;
  int32_t converged;
  int32_t boundary;
  double deviance;
  double null_deviance;
  double aic;
  double dispersion;
  double df_residual;
  double df_null;
  double theta; /* NaN for families without theta */
  int32_t used_gpu;
  int32_t fell_back_to_cpu;
  const char* device_name;   /* borrowed until free_glm */
  const char* device_reason; /* borrowed until free_glm */
} smkov_v1_glm_info;

enum { SMKOV_V1_KEEP_FITTED_NO = 0, SMKOV_V1_KEEP_FITTED_YES = 1, SMKOV_V1_KEEP_FITTED_AUTO = 2 };

typedef struct {
  const char* compress;         /* NULL or "auto", "on", "off" */
  int32_t keep_fitted;          /* SMKOV_V1_KEEP_FITTED_*, AUTO keeps up to 10,000 rows */
  const double* rank_tolerance; /* NULL uses the engine default */
  smkov_v1_values start;        /* one coefficient per column including intercept */
  smkov_v1_values etastart;     /* one initial linear predictor per observation */
  smkov_v1_values mustart;      /* one initial response mean per observation */
} smkov_v1_glm_control;

typedef struct {
  size_t effective_rows; /* number of rows used by the fitter */
  int32_t was_compressed;
  smkov_v1_values linear_predictors;
  smkov_v1_values fitted_values;
  smkov_v1_values working_weights;
  smkov_v1_values working_residuals;
} smkov_v1_glm_diagnostics;

/* Fit borrows the design and options for the call and returns an owned fit.
 * A NULL family gives Gaussian with identity link. A supplied family requires
 * both its family and link names. A NULL options pointer uses zero-initialized options. */
SMKOV_C_API int32_t smkov_v1_fit_glm(const smkov_v1_glm_design* design, smkov_v1_values response,
                                     const smkov_v1_glm_family* family,
                                     const smkov_v1_glm_options* options, smkov_v1_glm** out,
                                     char* message, size_t message_size);
/* Empty starts are omitted. Coefficient starts take precedence, then linear
 * predictors, then means. Observation starts use uncompressed rows unless
 * a coefficient start overrides them. NULL control uses the standard fit. */
SMKOV_C_API int32_t smkov_v1_fit_glm_with_control(
    const smkov_v1_glm_design* design, smkov_v1_values response, const smkov_v1_glm_family* family,
    const smkov_v1_glm_options* options, const smkov_v1_glm_control* control, smkov_v1_glm** out,
    char* message, size_t message_size);
SMKOV_C_API smkov_v1_glm_info smkov_v1_get_glm_info(const smkov_v1_glm* fit);
/* Diagnostic arrays borrow from the fit until free_glm. Retained arrays use
 * original observation order. Omitted arrays have count 0. */
SMKOV_C_API smkov_v1_glm_diagnostics smkov_v1_get_glm_diagnostics(const smkov_v1_glm* fit);
SMKOV_C_API void smkov_v1_free_glm(smkov_v1_glm* fit);

/* Predict on columns in training order with the same intercept setting. An empty
 * offset gives zero. Set response_scale to 0 for the linear predictor or 1
 * for its inverse link. Both output buffers hold output_count = design->rows
 * values. Pass NULL for standard_error to omit it. Penalized fits have no SEs. */
SMKOV_C_API int32_t smkov_v1_predict_glm(const smkov_v1_glm* fit, const smkov_v1_glm_design* design,
                                         smkov_v1_values offset, int32_t response_scale,
                                         double* prediction, double* standard_error,
                                         size_t output_count, char* message, size_t message_size);

/* Write a .smrate scalar expression over the named predictor columns, in
 * training order, using the inverse link for intensities without a training
 * offset or fitting bounds. Query byte_count with
 * a NULL output and zero capacity, then supply at least that many bytes.
 * The bytes exclude a terminal NUL. Unconverged fits and unsupported links fail. */
SMKOV_C_API int32_t smkov_v1_export_glm_rate(const smkov_v1_glm* fit,
                                             const char* const* column_names, size_t column_count,
                                             char* output, size_t capacity, size_t* byte_count,
                                             char* message, size_t message_size);

typedef struct {
  const char* state;
  /* one value or one per individual */
  smkov_v1_values mass;
  smkov_v1_values duration;
} smkov_v1_initial;

enum {
  SMKOV_V1_STATE_RATE,
  SMKOV_V1_TRANSITION_LUMP,
  SMKOV_V1_SCHEDULED_EVENT,
  SMKOV_V1_DURATION_EVENT
};

typedef struct {
  const char* state;  /* source for a transition lump */
  const char* target; /* for transition lumps */
  smkov_v1_function amount;
  smkov_v1_values event;
  const char* shared_core;         /* optional named amount */
  const smkov_v1_function* weight; /* optional weight for a shared core; default 1 */
} smkov_v1_payment;

typedef struct {
  const char* name;
  int32_t kind;
  const smkov_v1_payment* payments;
  size_t count;
} smkov_v1_component;

typedef struct {
  const char* name;
  smkov_v1_function amount;
} smkov_v1_cashflow_core;

enum {
  SMKOV_V1_OCCUPANCY,
  SMKOV_V1_DENSITY_MARGINAL,
  SMKOV_V1_DENSITY,
  SMKOV_V1_POINT_MASS,
  SMKOV_V1_COMPONENTS,
  SMKOV_V1_TAIL,
  SMKOV_V1_FULL
};
enum {
  SMKOV_V1_RAW,
  SMKOV_V1_RAW_ONE,
  SMKOV_V1_GROUP,
  SMKOV_V1_TOTAL,
  SMKOV_V1_BY_STATE,
  SMKOV_V1_BY_KIND
};
enum { SMKOV_V1_PROBABILITY, SMKOV_V1_CASHFLOW };

typedef struct {
  const char* name;
  int32_t kind; /* SMKOV_V1_PROBABILITY or SMKOV_V1_CASHFLOW */
  int32_t type; /* probability or view enum value, according to kind */
  const char* const* members;
  size_t member_count;
  int32_t cumulate;                /* 0 streams, 1 sums over the horizon */
  const smkov_v1_function* weight; /* optional view weight; default 1 */
} smkov_v1_output;

typedef struct {
  int32_t set; /* 0 or 1 */
  double value;
} smkov_v1_limit;

typedef struct {
  int32_t horizon;
  int32_t steps_per_unit;
  int32_t record_every; /* in solver steps */
  int32_t individuals;
  int32_t threads; /* 0 uses all available threads */
  smkov_v1_limit probability_limit;
  smkov_v1_limit intensity_limit;
  smkov_v1_limit payment_limit;
  const smkov_v1_initial* initial;
  size_t initial_count;
  const smkov_v1_component* cashflows;
  size_t cashflow_count;
  const smkov_v1_cashflow_core* cores;
  size_t core_count;
  const smkov_v1_output* outputs;
  size_t output_count; /* 0 requests occupancy */
  smkov_v1_cancel cancel;
  void* cancel_user;
} smkov_v1_request;

typedef struct {
  size_t states;
  size_t outputs;
  smkov_v1_values times;
  smkov_v1_values durations;
} smkov_v1_result_info;

typedef struct {
  const char* name;
  const int32_t* dimensions;
  size_t rank;
  smkov_v1_values data; /* column-major, first axis fastest */
} smkov_v1_array;

/* Preparation copies names and function descriptors. Solve borrows the
 * request while it runs. Handles created on success must be freed by this
 * ABI. On failure the out handle is set to NULL, and a supplied non-empty
 * message buffer receives a NUL-terminated error (possibly truncated). */
SMKOV_C_API int32_t smkov_v1_prepare(const char* const* states, size_t state_count,
                                     const smkov_v1_transition* transitions,
                                     size_t transition_count, smkov_v1_model** out, char* message,
                                     size_t message_size);
SMKOV_C_API int32_t smkov_v1_solve(const smkov_v1_model* model, const smkov_v1_request* request,
                                   smkov_v1_result** out, char* message, size_t message_size);
/* A nonempty horizons array overrides request->horizon. Pass one value or one per
 * individual, in time units spanning whole steps. Probabilities after an individual's
 * horizon are NaN. Its last stream interval may be partial, and later intervals are zero. */
SMKOV_C_API int32_t smkov_v1_solve_portfolio(const smkov_v1_model* model,
                                             const smkov_v1_request* request,
                                             smkov_v1_values horizons, smkov_v1_result** out,
                                             char* message, size_t message_size);
/* Return the weighted portfolio totals with a singleton individual axis.
 * Empty weights mean unit weights. Otherwise pass one finite, non-negative
 * value or one per individual. Horizons follow smkov_v1_solve_portfolio(). */
SMKOV_C_API int32_t smkov_v1_solve_aggregate(const smkov_v1_model* model,
                                             const smkov_v1_request* request,
                                             smkov_v1_values horizons, smkov_v1_values weights,
                                             smkov_v1_result** out, char* message,
                                             size_t message_size);

typedef struct {
  const char* device;          /* NULL or "auto", "cpu", "gpu", "gpu:1d", "gpu:2d", "gpu:cohort" */
  const char* precision;       /* NULL or "float64", "mixed", "float32" */
  const int32_t* device_index; /* NULL for automatic selection, or a zero-based OpenCL index */
  int32_t max_chunk;           /* maximum number of individuals per GPU launch (0 = automatic) */
  int32_t require_device;      /* 1 makes a GPU execution failure an error (default 0 = fallback) */
  smkov_v1_values horizons;    /* empty uses request->horizon */
  const smkov_v1_values* weights; /* non-NULL requests aggregation, with empty for unit weights */
  const char* kernel;             /* NULL or "auto" (default), or "generic" */
} smkov_v1_execution_options;

/* Options can be zero-initialized or NULL to use the automatic device and FP64. */
SMKOV_C_API int32_t smkov_v1_solve_with_options(const smkov_v1_model* model,
                                                const smkov_v1_request* request,
                                                const smkov_v1_execution_options* options,
                                                smkov_v1_result** out, char* message,
                                                size_t message_size);
/* Prepare reusable topology and output routing without running model functions.
 * Rerunning uses the current model functions, request values, and execution options.
 * If routing changes, solve_prepared builds a plan for that call.
 * Free each owning plan with smkov_v1_free_projection_plan(). */
SMKOV_C_API int32_t smkov_v1_prepare_projection(const smkov_v1_model* model,
                                                const smkov_v1_request* request,
                                                smkov_v1_projection_plan** out, char* message,
                                                size_t message_size);
SMKOV_C_API int32_t smkov_v1_solve_prepared(const smkov_v1_projection_plan* plan,
                                            const smkov_v1_model* model,
                                            const smkov_v1_request* request,
                                            const smkov_v1_execution_options* options,
                                            smkov_v1_result** out, char* message,
                                            size_t message_size);
SMKOV_C_API void smkov_v1_free_projection_plan(smkov_v1_projection_plan* plan);
/* 1 if the plan supplied to solve_prepared matched the routing and was used. */
SMKOV_C_API int32_t smkov_v1_used_projection_plan(const smkov_v1_result* result);

SMKOV_C_API void smkov_v1_free_model(smkov_v1_model* model);
SMKOV_C_API void smkov_v1_free_result(smkov_v1_result* result);

typedef struct {
  size_t individuals;
  size_t groups;
  double total_weight;
} smkov_v1_aggregation_info;

/* Zero fields for a result from an unaggregated solve or a NULL result. */
SMKOV_C_API smkov_v1_aggregation_info smkov_v1_aggregation(const smkov_v1_result* result);

typedef struct {
  const char* mode; /* "cpu", "gpu-1d", "gpu-2d-coop", "gpu-cohort", or "mixed" */
  const char* precision;
  const char* device_name;
  const char* fallback_reason; /* empty when the selected device ran */
  int32_t chunks;
  const char* kernel; /* "generic", "compiled", "gpu", or "mixed" */
  int32_t row_groups; /* number of shared IR row groups formed */
} smkov_v1_execution_report;

/* Execution reports from any solve (one per batch in solve_with_options, or one
 * summary report for plain solve calls). Report strings live as long as the result. */
SMKOV_C_API size_t smkov_v1_execution_count(const smkov_v1_result* result);
SMKOV_C_API int32_t smkov_v1_get_execution(const smkov_v1_result* result, size_t batch,
                                           smkov_v1_execution_report* out);

/* Returned pointers are valid until free_result. Lookup returns a null
 * pointer or zero on an invalid handle or index. No result values are copied. */
SMKOV_C_API smkov_v1_result_info smkov_v1_info(const smkov_v1_result* result);
SMKOV_C_API const char* smkov_v1_state(const smkov_v1_result* result, size_t state);
SMKOV_C_API const char* smkov_v1_output_name(const smkov_v1_result* result, size_t output);
SMKOV_C_API size_t smkov_v1_array_count(const smkov_v1_result* result, size_t output);
SMKOV_C_API int32_t smkov_v1_get_array(const smkov_v1_result* result, size_t output, size_t array,
                                       smkov_v1_array* out);
SMKOV_C_API const char* smkov_v1_axis(const smkov_v1_result* result, size_t output, size_t array,
                                      size_t axis);

typedef struct {
  int32_t index; /* -1 for the host CPU, or a zero-based OpenCL device index */
  const char* name;
  const char* vendor;
  const char* driver;
  uint32_t compute_units;
  uint64_t memory_bytes; /* OpenCL global memory, 0 for the host CPU */
  int32_t supports_float64;
  int32_t supports_float32;
  const char* float64_reason;
  const char* float32_reason;
} smkov_v1_device;

/* Snapshot of the host CPU followed by OpenCL GPUs, including unavailable GPUs.
 * Strings returned by get_device are valid until free_device_list. An invalid
 * handle or position gives 0 from get_device. A valid row gives 1. */
SMKOV_C_API int32_t smkov_v1_list_devices(smkov_v1_device_list** out, char* message,
                                          size_t message_size);
/* Default CPU thread limit used when request->threads is 0. */
SMKOV_C_API int32_t smkov_v1_available_threads(void);
SMKOV_C_API size_t smkov_v1_device_count(const smkov_v1_device_list* list);
SMKOV_C_API int32_t smkov_v1_get_device(const smkov_v1_device_list* list, size_t position,
                                        smkov_v1_device* out);
SMKOV_C_API void smkov_v1_free_device_list(smkov_v1_device_list* list);

/* Language-agnostic IR v2 graph construction and in-process JIT compilation.
 * Node builders return a zero-based node id on success, or -1 on error. */
SMKOV_C_API int32_t smkov_v1_ir_create(smkov_v1_ir** out, char* message, size_t message_size);
/* Decode a portable fitted rate. Pass its zero-based output node and feature
 * names to smkov_v1_ir_compile() or smkov_v1_bind_ir(). Free it with smkov_v1_ir_free(). */
SMKOV_C_API int32_t smkov_v1_ir_decode_rate(const char* bytes, size_t byte_count, smkov_v1_ir** out,
                                            int32_t* out_node, char* message, size_t message_size);
SMKOV_C_API void smkov_v1_ir_free(smkov_v1_ir* ir);
SMKOV_C_API int32_t smkov_v1_ir_const(smkov_v1_ir* ir, double value);
SMKOV_C_API int32_t smkov_v1_ir_leaf(smkov_v1_ir* ir, const char* name);
SMKOV_C_API int32_t smkov_v1_ir_ext(smkov_v1_ir* ir, const char* name);
SMKOV_C_API int32_t smkov_v1_ir_op(smkov_v1_ir* ir, const char* op, const int32_t* args,
                                   size_t arg_count);
/* Diagnostic from the most recent IR builder call on this handle, or "" after
 * a successful call. Valid until the next builder call or smkov_v1_ir_free(). */
SMKOV_C_API const char* smkov_v1_ir_last_error(const smkov_v1_ir* ir);

/* Compile an IR node in process (AVX2+FMA machine code when available and
 * allow_jit != 0, else portable SIMD bytecode). Cached in the core LRU cache. */
SMKOV_C_API int32_t smkov_v1_ir_compile(const smkov_v1_ir* ir, int32_t out_node,
                                        const char* const* data_names, size_t data_count,
                                        const char* const* param_names, size_t param_count,
                                        int32_t allow_jit, smkov_v1_compiled_fn** out,
                                        char* message, size_t message_size);
SMKOV_C_API void smkov_v1_compiled_fn_free(smkov_v1_compiled_fn* fn);
SMKOV_C_API int32_t smkov_v1_compiled_fn_is_jit(const smkov_v1_compiled_fn* fn);
SMKOV_C_API int32_t smkov_v1_compiled_fn_eval_row(const smkov_v1_compiled_fn* fn, double time,
                                                  const double* duration, int32_t count,
                                                  const double* data, const double* const* params,
                                                  const size_t* param_lengths, size_t param_count,
                                                  double* out, char* message, size_t message_size);

/* Bind an IR graph or native row function to covariate columns and parameters
 * for zero-callback use inside smkov_v1_transition / smkov_v1_payment /
 * smkov_v1_output. Wrap the handle with smkov_v1_bound_function(). */
SMKOV_C_API int32_t smkov_v1_bind_ir(const smkov_v1_ir* ir, int32_t out_node,
                                     const char* const* data_names, const double* const* data_cols,
                                     size_t data_count, int32_t individuals,
                                     const char* const* param_names,
                                     const double* const* param_vals, const size_t* param_lengths,
                                     size_t param_count, int32_t allow_jit, smkov_v1_bound_fn** out,
                                     char* message, size_t message_size);
SMKOV_C_API int32_t smkov_v1_bind_native(smkov_v1_row_fn row_fn, smkov_v1_points_fn points_fn,
                                         const double* x, size_t x_count, int32_t nx,
                                         const double* par, size_t par_count, uint32_t axes,
                                         smkov_v1_bound_fn** out, char* message,
                                         size_t message_size);
SMKOV_C_API void smkov_v1_bound_fn_free(smkov_v1_bound_fn* fn);
SMKOV_C_API smkov_v1_function smkov_v1_bound_function(const smkov_v1_bound_fn* fn);

/* Read an XGBoost JSON model. Optional feature names replace those in the file
 * in training column order. The returned covariate names exclude t and d and
 * remain valid until free. Binding copies the covariates' prepared paths. */
SMKOV_C_API int32_t smkov_v1_xgboost_read(const char* bytes, size_t byte_count,
                                          const char* const* features, size_t feature_count,
                                          smkov_v1_xgboost** out, char* message,
                                          size_t message_size);
SMKOV_C_API void smkov_v1_xgboost_free(smkov_v1_xgboost* model);
SMKOV_C_API size_t smkov_v1_xgboost_columns(const smkov_v1_xgboost* model);
SMKOV_C_API const char* smkov_v1_xgboost_column(const smkov_v1_xgboost* model, size_t index);
/* Each column has individuals entries. Use baseline 1 for an unscaled prediction. */
SMKOV_C_API int32_t smkov_v1_bind_xgboost(const smkov_v1_xgboost* model,
                                          const double* const* columns, size_t column_count,
                                          int32_t individuals, double baseline, int32_t threads,
                                          smkov_v1_bound_fn** out, char* message,
                                          size_t message_size);

/* Runtime capability strings (NUL-terminated UTF-8, valid for process lifetime). */
SMKOV_C_API const char* smkov_v1_jit_arch(void);
SMKOV_C_API const char* smkov_v1_simd_info(void);

#ifdef __cplusplus
}
#endif

#undef SMKOV_C_API
#endif
