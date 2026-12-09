#ifndef SMKOV_R_ERRORS_H
#define SMKOV_R_ERRORS_H

#include <Rcpp.h>
#include <smkov/base/error.h>

#include <new>
#include <string>

// Run engine code and raise its errors as R errors. A user error from the
// engine keeps its own message. An allocation failure raises `out_of_memory`,
// which names the inputs that size the working storage.
#define SM_R_ERRORS_OR(out_of_memory, ...) \
  try {                                    \
    __VA_ARGS__                            \
  } catch (const smkov::error& e) {        \
    Rcpp::stop(std::string(e.what()));     \
  } catch (const std::bad_alloc&) {        \
    Rcpp::stop(out_of_memory);             \
  }

#define SM_R_ERRORS(...)                                                             \
  SM_R_ERRORS_OR(                                                                    \
      "Out of memory: smkov could not allocate its working storage. Reduce "         \
      "`horizon` * `steps_per_unit`, the number of individuals or `batch_size`, or " \
      "set duration_limits(probability = ).",                                        \
      __VA_ARGS__)

#endif  // SMKOV_R_ERRORS_H
