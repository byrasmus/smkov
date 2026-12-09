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
typedef struct smkov_v1_result smkov_v1_result;
typedef struct smkov_v1_ir smkov_v1_ir;
typedef struct smkov_v1_compiled_fn smkov_v1_compiled_fn;
typedef struct smkov_v1_bound_fn smkov_v1_bound_fn;
typedef struct smkov_v1_xgboost smkov_v1_xgboost;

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
  uint32_t axes;   /* bitmask of inputs read by evaluate */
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
SMKOV_C_API void smkov_v1_free_model(smkov_v1_model* model);
SMKOV_C_API void smkov_v1_free_result(smkov_v1_result* result);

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
