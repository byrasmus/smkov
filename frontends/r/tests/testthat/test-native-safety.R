# Compiled functions handed in with sm_native() are validated before use.

native_model <- function(spec) {
  ss <- ss_id()
  build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = f_recov,
      "disabled -> dead" = spec
    )
  )
}

test_that("large parameter checks are local to the solve and exclude captures", {
  block <- function(params, cache, captured = NULL, size = 4096L) {
    nat <- list(params = "curve", values = captured, param_lengths = size)
    smkov:::native_block(nat, list(), params, 1L, "curve test", cache = cache)$par
  }
  cache <- new.env(parent = emptyenv())
  params <- list(curve = seq_len(4096L))
  expected <- block(params, NULL)
  expect_identical(block(params, cache), expected)
  expect_identical(block(params, cache), expected)
  expect_error(block(params, cache, size = 4095L), "declared with")
  bad <- params
  bad$curve[4096L] <- NA_integer_
  expect_error(block(params, cache, bad), "parameters contain NA")
  expect_error(block(bad, new.env(parent = emptyenv())), "parameters contain NA")
})

test_that("GPU IR registration rejects missing and collapsed node IDs", {
  pointer <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  register <- function(graph, stage = NULL) {
    smkov:::.sm_gpu_register_ir(
      pointer,
      graph,
      length(graph$op),
      character(),
      character(),
      integer(),
      0L,
      stage = stage
    )
  }
  missing_id <- list(
    op = c("const", "neg"),
    args = list(integer(), NA_integer_),
    val = c(0.25, NA_real_),
    name = rep(NA_character_, 2L)
  )
  repeated <- list(
    op = rep("const", 2L),
    args = list(integer(), integer()),
    val = rep(0.25, 2L),
    name = rep(NA_character_, 2L)
  )
  valid <- lapply(repeated, head, n = 1L)
  stage <- list(
    stage_par_start = 0L,
    b_data_col = 0L,
    par_head_base = 0L,
    cuts = NA_integer_,
    cut_varies_d = FALSE
  )
  expect_error(register(missing_id), "missing IR argument id")
  expect_error(register(repeated), "IR graph repeats node 2")
  expect_error(register(valid, stage), "missing IR node id")
})

test_that("a valid tagged pointer is accepted and gives the right numbers", {
  p <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  r <- solve_model(
    native_model(sm_native(p)),
    "healthy",
    2,
    6,
    record_interval = 1,
    data = portfolio,
    threads = 1
  )
  ref <- solve_model(
    native_model(0.05),
    "healthy",
    2,
    6,
    record_interval = 1,
    data = portfolio,
    threads = 1
  )
  expect_equal(r$probability, ref$probability, tolerance = 1e-14)
})

test_that("pointers not made by sm_pointer()/sm_row_pointer() are rejected", {
  p <- smkov:::.sm_test_pointer(0L, 1L, 0L, 0L, FALSE)
  expect_error(sm_native(p), "was not created with")
  expect_error(sm_native(1), "external pointer")
  expect_error(sm_native(new("externalptr")), "not a valid function pointer")
})

test_that("pointers built for another interface version are rejected", {
  p <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi() + 1L, 0L, 0L, TRUE)
  expect_error(sm_native(p), "interface version")
})

test_that("declared data columns and parameter counts must match", {
  p <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 1L, 2L, TRUE)
  expect_error(sm_native(p), "reads 1 data column")
  spec <- sm_native(p, data = "age", params = c("a", "b"))
  expect_error(
    solve_model(
      native_model(spec),
      "healthy",
      1,
      4,
      data = portfolio,
      params = list(a = 1),
      threads = 1
    ),
    "'b' is not in `params`"
  )
  expect_error(
    solve_model(
      native_model(spec),
      "healthy",
      1,
      4,
      data = portfolio,
      params = list(a = 1, b = c(1, 2)),
      threads = 1
    ),
    "reads 2 parameter"
  )
  expect_error(
    solve_model(
      native_model(spec),
      "healthy",
      1,
      4,
      data = portfolio,
      params = list(a = 1, b = NA_real_),
      threads = 1
    ),
    "contain NA"
  )
  expect_error(
    solve_model(
      native_model(sm_native(p, data = "nope", params = c("a", "b"))),
      "healthy",
      1,
      4,
      data = portfolio,
      params = list(a = 1, b = 2),
      threads = 1
    ),
    "not a data column"
  )
  ok <- solve_model(
    native_model(spec),
    "healthy",
    1,
    4,
    data = portfolio,
    params = list(a = 1, b = 2),
    threads = 1
  )
  expect_true(all(is.finite(ok$probability)))
})

test_that("functions returning NaN are rejected before the solve", {
  p <- smkov:::.sm_test_pointer(1L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  expect_error(
    solve_model(native_model(sm_native(p)), "healthy", 1, 4, data = portfolio, threads = 1),
    "returned NaN.*not run"
  )
})

test_that("R functions returning NA are rejected", {
  bad <- function(t, age) ifelse(age > 50, NA, 0.01)
  expect_error(
    solve_model(native_model(bad), "healthy", 1, 4, data = portfolio, threads = 1),
    "NA or NaN"
  )
})

test_that("non-finite results are rejected", {
  big <- function(salary) salary * 1e308
  cf <- cashflows(ss_id(), a = cf_state_rate(healthy = big))
  expect_error(
    solve_model(model_id(), "healthy", 1, 4, data = portfolio, cashflows = cf, threads = 1),
    "non-finite"
  )
})

test_that("the shipped example package compiles, rejects bad code and computes", {
  skip_if_not(slow_tests(), "builds and installs a package: runs with SM_TEST_SLOW=1")
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.which("make")) ||
      nzchar(Sys.getenv("RTOOLS44_HOME")) ||
      nzchar(Sys.getenv("RTOOLS45_HOME")),
    "no build toolchain"
  )
  src <- system.file("examples", "disabilityhazards", package = "smkov")
  skip_if(!nzchar(src), "example not installed")
  lib <- withr::local_tempdir()
  work <- withr::local_tempdir()
  install_copy <- function(edit = NULL) {
    dir <- file.path(work, paste0("pkg", sample.int(1e6, 1)), "disabilityhazards")
    dir.create(dirname(dir), recursive = TRUE)
    file.copy(src, dirname(dir), recursive = TRUE)
    if (!is.null(edit)) {
      f <- file.path(dir, "src", "hazards.cpp")
      writeLines(edit(readLines(f)), f)
    }
    Rcpp::compileAttributes(dir)
    out <- suppressWarnings(system2(
      file.path(R.home("bin"), "R"),
      c("CMD", "INSTALL", "--no-test-load", paste0("--library=", shQuote(lib)), shQuote(dir)),
      stdout = TRUE,
      stderr = TRUE
    ))
    list(
      ok = is.null(attr(out, "status")) || attr(out, "status") == 0,
      log = paste(out, collapse = "\n")
    )
  }
  # reading a data column that was not declared does not compile
  bad <- install_copy(function(x) {
    sub("const double age = in.x<0>();", "const double age = in.x<1>();", x, fixed = TRUE)
  })
  expect_false(bad$ok)
  expect_match(bad$log, "data column index out of range")
  # a signature that does not match the declared sizes does not compile
  # reading a parameter beyond the declared count does not compile
  bad <- install_copy(function(x) {
    sub(
      "SM_POINT_SOURCE(disabled_mortality, 1, 3,",
      "SM_POINT_SOURCE(disabled_mortality, 1, 2,",
      x,
      fixed = TRUE
    )
  })
  expect_false(bad$ok)
  # GCC: "static assertion failed: smkov: ..."; Clang adds "due to requirement '...'"
  expect_match(bad$log, "static.?assert(ion)? failed[^\n]*smkov:")
  # a missing name does not compile
  bad <- install_copy(function(x) sub("\"mort_b\", \"mort_c\")", "\"mort_b\")", x, fixed = TRUE))
  expect_false(bad$ok)
  expect_match(bad$log, "one name per data column")
  # the original installs and matches the equivalent R functions
  good <- install_copy()
  expect_true(good$ok, info = good$log)
  withr::local_libpaths(lib, action = "prefix")
  ns <- loadNamespace("disabilityhazards")
  ss <- ss_id()
  pars <- ns$default_parameters()
  m_c <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = ns$recovery(),
      "disabled -> dead" = ns$disabled_mortality()
    )
  )
  m_r <- build_model(
    ss,
    transitions = list(
      "healthy -> disabled" = f_onset,
      "healthy -> dead" = f_mort_h,
      "disabled -> healthy" = function(d) 0.8 * exp(-0.7 * d) + 0.05,
      "disabled -> dead" = function(t, d, age) {
        0.0002 * exp(0.08 * (age + t - 20)) * (1 + 0.5 * exp(-d))
      }
    )
  )
  cf_c <- cashflows(ss, annuity = cf_state_rate(disabled = ns$disability_annuity()))
  cf_r <- cashflows(
    ss,
    annuity = cf_state_rate(disabled = function(d, salary) ifelse(d >= 0.25, 0.6 * salary, 0))
  )
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  a <- solve_model(
    m_c,
    "healthy",
    5,
    12,
    data = portfolio,
    params = pars,
    record_interval = 1,
    cashflows = cf_c,
    threads = 2
  )
  b <- solve_model(
    m_r,
    "healthy",
    5,
    12,
    data = portfolio,
    record_interval = 1,
    cashflows = cf_r,
    threads = 2
  )
  expect_equal(a$probability, b$probability, tolerance = 1e-12)
  expect_equal(a$cashflows, b$cashflows, tolerance = 1e-12)
  rep_c <- sm_report(a)
  pkg_rows <- rep_c$table[
    grepl("disabled -> |cf_state_rate\\(\\) payment 'disabled'", rep_c$table$leaf),
    ,
    drop = FALSE
  ]
  expect_identical(nrow(pkg_rows), 3L)
  expect_true(all(pkg_rows$tier == "A-opaque"))
  expect_error(
    solve_model(m_c, "healthy", 1, 4, data = portfolio, params = pars[-1], threads = 1),
    "is not in `params`"
  )
})

test_that("sm_native classifies source-backed pointers as A-opaque and plain pointers as B", {
  withr::local_options(smkov.report = TRUE, smkov.hints = FALSE)
  p_plain <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  p_src <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE, "return 0.05;")
  r_plain <- solve_model(
    native_model(sm_native(p_plain, depends = "d")),
    "healthy",
    2,
    4,
    data = portfolio,
    threads = 1
  )
  r_src <- solve_model(
    native_model(sm_native(p_src, depends = "d")),
    "healthy",
    2,
    4,
    data = portfolio,
    threads = 1
  )
  expect_equal(r_src$probability, r_plain$probability, tolerance = 0)
  t_plain <- sm_report(r_plain)$table
  t_src <- sm_report(r_src)$table
  row_plain <- t_plain[grepl("disabled -> dead", t_plain$leaf), , drop = FALSE]
  row_src <- t_src[grepl("disabled -> dead", t_src$leaf), , drop = FALSE]
  expect_identical(row_plain$tier, "B")
  expect_identical(row_plain$code, "N10")
  expect_identical(row_src$tier, "A-opaque")
  expect_identical(row_src$code, "")
})

test_that("names compiled into a pointer are used and checked", {
  p <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  expect_null(smkov:::.sm_ptr_names(p))
  expect_error(sm_native(p, data = "age"), "reads 0 data column")
})

test_that("compiled functions with stack arrays and long rows run safely (mingw AVX alignment)", {
  skip_on_cran()
  skip_if_not(
    nzchar(Sys.getenv("RTOOLS44_HOME")) ||
      nzchar(Sys.getenv("RTOOLS45_HOME")) ||
      nzchar(Sys.which("g++")),
    "no C++ toolchain"
  )
  local_test_cache()
  f <- sm_cpp(
    "
    double v[32], g[32];
    for (int j = 0; j < 32; ++j) v[j] = sin((d + x) * (j + 1) * 0.1);
    for (int layer = 0; layer < 3; ++layer) {
      for (int j = 0; j < 32; ++j) g[j] = 0.0;
      for (int i = 0; i < 32; ++i) for (int j = 0; j < 32; ++j) g[j] += v[i] * w_[i * 32 + j];
      for (int j = 0; j < 32; ++j) v[j] = tanh(g[j]);
    }
    double m = 0.0;
    for (int j = 0; j < 32; ++j) m += v[j];
    return 0.1 + 0.01 * m;",
    data = "x",
    params = "w"
  )
  ss <- state_space(c("a", "b"), c("a -> b", "b -> a"))
  m <- build_model(ss, transitions = list("a -> b" = f, "b -> a" = f))
  r <- solve_model(
    m,
    "a",
    30,
    12,
    data = data.frame(x = seq(0, 1, length.out = 9)),
    params = list(w = sin(seq_len(1024)) / 6),
    record_interval = 30,
    cashflows = cashflows(ss, r = cf_state_rate(a = sm_sum(1, sm_product(5, f)))),
    views = list(t = view_total(cumulate = TRUE))
  )
  expect_true(all(is.finite(r$probability)))
  expect_equal(rowSums(r$probability[2, , ]), rep(1, 9), tolerance = 1e-12, ignore_attr = TRUE)
})

test_that("a missing or infinite data value is reported by column and row of `data`", {
  # Batches and portfolio buckets hold a subset of the rows; the message names
  # the row of the data the user passed.
  data <- portfolio
  data$age[3L] <- NA
  for (horizon in list(1, c(1, 2, 1, 2))) {
    expect_error(
      solve_model(model_id(), "healthy", horizon, 4, data = data, batch_size = 2L, threads = 1),
      "data column 'age' has NA in row 3"
    )
  }
  data$age[3L] <- 50
  data$age[4L] <- Inf
  expect_error(
    solve_model(model_id(), "healthy", 1, 4, data = data, batch_size = 2L, threads = 1),
    "data column 'age' has an infinite value in row 4"
  )
  # A finite input whose intensity overflows is reported for the same row.
  data$age[4L] <- 1e5
  expect_error(
    solve_model(model_id(), "healthy", 1, 4, data = data, batch_size = 2L, threads = 1),
    "returned Inf .* for individual 4;"
  )
  # aggregate = TRUE solves one representative per group of equal rows.
  for (horizon in list(1, c(1, 2, 1, 2))) {
    grouped <- portfolio[c(1, 1, 3, 2), ]
    grouped$age[3L] <- NA
    expect_error(
      solve_model(model_id(), "healthy", horizon, 4, data = grouped, aggregate = TRUE, threads = 1),
      "has NA in row 3"
    )
  }
})

test_that("Makeconf comments do not reach the compiler command", {
  etc <- withr::local_tempdir()
  writeLines(
    c(
      "OPENMP = -fopenmp",
      "SHLIB_CXX17LDFLAGS = -shared# $(UNUSED)",
      "CXX17 = g++ # the default compiler",
      "CXX17FLAGS = -O2 $(OPENMP) # $(shell date)",
      "CXX17PICFLAGS = -DMARK=\\#1 # escaped"
    ),
    file.path(etc, "Makeconf")
  )
  get <- smkov:::cpp_read_makeconf(etc)
  expect_identical(get("SHLIB_CXX17LDFLAGS"), "-shared")
  expect_identical(get("CXX17"), "g++")
  expect_identical(get("CXX17FLAGS"), "-O2 -fopenmp")
  expect_identical(get("CXX17PICFLAGS"), "-DMARK=\\#1")
})

test_that("the parsed Makeconf gives what R CMD config answers", {
  skip_if_not(has_compiler() && nzchar(Sys.which("make")), "no C++ toolchain")
  get <- smkov:::cpp_read_makeconf()
  tokens <- function(x) strsplit(trimws(x), "[[:space:]]+")[[1L]]
  for (name in c("CXX17", "CXX17STD", "CXX17FLAGS", "CXX17PICFLAGS", "SHLIB_CXX17LDFLAGS")) {
    parsed <- get(name)
    # NULL sends the question to R CMD config
    if (!is.null(parsed)) {
      # Makeconf alone: a personal Makevars may name another compiler
      args <- c("CMD", "config", "--no-user-files", "--no-site-files", name)
      config <- system2(file.path(R.home("bin"), "R"), args, stdout = TRUE)
      expect_identical(tokens(parsed), tokens(paste(config, collapse = " ")), label = name)
    }
  }
})
