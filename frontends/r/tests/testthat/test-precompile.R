# sm_precompile(): the code solve_model() compiles, written into a package and
# compiled when it is installed; solve_model() finds it instead of compiling
# (R/precompile.R).

pre_toolchain <- function() {
  nzchar(Sys.which("g++")) ||
    nzchar(Sys.which("clang++")) ||
    nzchar(Sys.getenv("RTOOLS44_HOME")) ||
    nzchar(Sys.getenv("RTOOLS45_HOME"))
}

# A package folder with a DESCRIPTION and NAMESPACE as given.
fake_package <- function(
  dir,
  linking = "Rcpp, smkov",
  imports = "Rcpp, smkov",
  namespace = c("useDynLib(fakepkg, .registration = TRUE)", "importFrom(Rcpp, sourceCpp)")
) {
  dir.create(dir, recursive = TRUE)
  writeLines(
    c(
      "Package: fakepkg",
      "Version: 0.1",
      if (nzchar(linking)) paste("LinkingTo:", linking),
      if (nzchar(imports)) paste("Imports:", imports)
    ),
    file.path(dir, "DESCRIPTION")
  )
  writeLines(namespace, file.path(dir, "NAMESPACE"))
  dir
}

test_that("sm_precompile() says what a package lacks, and refuses what is not a package", {
  work <- withr::local_tempdir()
  run <- function() stop("not evaluated")
  expect_error(sm_precompile(c("a", "b"), run()), "`path`")
  f <- file.path(work, "a_file")
  writeLines("x", f)
  expect_error(sm_precompile(f, run()), "is a file")
  other <- file.path(work, "other")
  dir.create(other)
  writeLines("x", file.path(other, "notes.txt"))
  expect_error(sm_precompile(other, run()), "not a package folder")
  expect_error(sm_precompile(file.path(work, "1bad"), run()), "not a valid package name")

  bare <- fake_package(file.path(work, "bare"), linking = "", imports = "smkov", namespace = "")
  err <- tryCatch(sm_precompile(bare, run()), error = conditionMessage)
  expect_match(err, "LinkingTo: Rcpp (DESCRIPTION)", fixed = TRUE)
  expect_match(err, "LinkingTo: smkov (DESCRIPTION)", fixed = TRUE)
  expect_match(err, "Imports: Rcpp (DESCRIPTION)", fixed = TRUE)
  expect_match(err, "useDynLib(fakepkg, .registration = TRUE) (NAMESPACE)", fixed = TRUE)
  expect_match(err, "importFrom(Rcpp, sourceCpp) (NAMESPACE)", fixed = TRUE)
  # a version in a field is not part of the name
  ok <- fake_package(file.path(work, "versioned"), linking = "Rcpp, smkov (>= 0.1)")
  expect_identical(smkov:::precompile_package(ok)$name, "fakepkg")
})

test_that("Makevars are written if missing, and missing flags are named if not", {
  src <- withr::local_tempdir()
  written <- smkov:::precompile_makevars(src)
  expect_setequal(basename(written), c("Makevars", "Makevars.win"))
  base <- smkov:::cpp_base_flags()
  expect_match(base, "-fopenmp-simd -fno-math-errno", fixed = TRUE)
  expect_match(base, "-DSMKOV_OPENMP_SIMD", fixed = TRUE)
  expect_match(
    paste(readLines(file.path(src, "Makevars")), collapse = "\n"),
    base,
    fixed = TRUE
  )
  expect_match(
    paste(readLines(file.path(src, "Makevars.win")), collapse = "\n"),
    "SMKOV_WIN_AVX2",
    fixed = TRUE
  )
  # the user's own files are never changed
  writeLines("PKG_CXXFLAGS = -ftree-vectorize", file.path(src, "Makevars"))
  expect_message(again <- smkov:::precompile_makevars(src), "add -fopenmp-simd -fno-math-errno")
  expect_length(again, 0L)
  expect_identical(readLines(file.path(src, "Makevars")), "PKG_CXXFLAGS = -ftree-vectorize")
})

test_that("the Makevars.win lines add the AVX2 flags only when the compiler targets x86-64", {
  make <- Sys.which("make")
  skip_if(!nzchar(make), "no make")
  src <- withr::local_tempdir()
  smkov:::precompile_makevars(src)
  # CXX is set after the file, as R's Makeconf does; `echo` stands in for the
  # compiler's -dumpmachine
  show <- file.path(src, "show.mk")
  writeLines(c("show:", "\t@echo \"[$(PKG_CXXFLAGS)]\""), show)
  flags <- function(target) {
    system2(
      make,
      c(
        "-s",
        "-f",
        shQuote(file.path(src, "Makevars.win")),
        "-f",
        shQuote(show),
        shQuote(paste0("CXX=echo ", target)),
        "show"
      ),
      stdout = TRUE
    )
  }
  x86 <- flags("x86_64-w64-mingw32")
  expect_match(x86, "-DSMKOV_WIN_AVX2 -Wa,-muse-unaligned-vector-move", fixed = TRUE)
  expect_match(x86, "-fopenmp-simd", fixed = TRUE)
  arm <- flags("aarch64-w64-mingw32")
  expect_no_match(arm, "SMKOV_WIN_AVX2|muse-unaligned")
  expect_match(arm, "-fopenmp-simd", fixed = TRUE)
  expect_output(sm_package_flags(), "PKG_CXXFLAGS = $(SM_WIN_AVX2)", fixed = TRUE)
})

test_that("a solve that compiles nothing has nothing to precompile, and writes nothing", {
  withr::local_options(smkov.kernel = "generic", smkov.auto_r = FALSE)
  dir <- file.path(withr::local_tempdir(), "nothing")
  model <- model_id()
  expect_error(
    sm_precompile(dir, solve_model(model, "healthy", 1, 4, data = portfolio)),
    "compiled nothing"
  )
  expect_false(file.exists(file.path(dir, "src", "sm_precompiled.cpp")))
  # recording stops when sm_precompile() returns, also after an error
  expect_null(smkov:::.sm_env$recording)
})

test_that("a package's table is used only if it was compiled against these headers", {
  withr::local_options(smkov.hints = TRUE)
  e <- smkov:::.sm_env
  old <- e$hinted
  e$hinted <- NULL
  withr::defer(e$hinted <- old)
  reg <- list(
    seen = character(),
    native = list(keys = character(), values = list()),
    kernel = list(keys = character(), values = list())
  )
  ptr <- smkov:::.sm_test_pointer(0L, smkov:::.sm_plugin_abi(), 0L, 0L, TRUE)
  table <- function(headers = smkov:::headers_hash("compiled")) {
    list(
      format = 1L,
      headers = headers,
      plugin_abi = smkov:::.sm_plugin_abi(),
      kernel_abi = smkov:::.sm_kernel_abi(),
      dispatch = TRUE,
      native = list(key = "abc", simd = TRUE, row = list(ptr), points = list(ptr)),
      kernel = list(key = character(), solve = list(), work = list(), check = list())
    )
  }
  good <- smkov:::precompiled_add(reg, "goodpkg", new.env(), function() table())
  expect_identical(good$native$keys, "abc")
  expect_identical(good$native$values[[1]]$pkg$ns, "goodpkg")
  expect_message(
    stale <- smkov:::precompiled_add(reg, "stalepkg", new.env(), function() table("other")),
    "precompiled for another version of smkov"
  )
  expect_length(stale$native$keys, 0L)
  expect_message(
    bad <- smkov:::precompiled_add(reg, "badpkg", new.env(), function() list(format = 2L)),
    "cannot read"
  )
  expect_length(bad$native$keys, 0L)
  # a table that fails is not used either
  expect_message(
    failed <- smkov:::precompiled_add(reg, "failpkg", new.env(), function() stop("boom")),
    "cannot read"
  )
  expect_length(failed$native$keys, 0L)
})

test_that("a package built with sm_precompile() solves without compiling anything", {
  skip_if_not(slow_tests(), "builds and installs a package: runs with SM_TEST_SLOW=1")
  skip_on_cran()
  skip_if_not(pre_toolchain(), "no C++ toolchain")
  work <- withr::local_tempdir()
  lib <- file.path(work, "lib")
  dir.create(lib)
  # The model as the package's users write it: a plain R function compiled in
  # parts, an sm_r() function, an sm_cpp() expression split by its inputs,
  # functions of one input that stay in R, and a kernel for the structure.
  model_file <- file.path(work, "model.R")
  writeLines(
    c(
      paste0(
        "ss <- state_space(c('healthy', 'disabled', 'dead'), ",
        "c('healthy -> disabled', 'healthy -> dead',"
      ),
      "                  'disabled -> healthy', 'disabled -> dead'))",
      "model <- build_model(ss, transitions = list(",
      "  'healthy -> disabled' = function(t, age) 0.0041 * exp(0.061 * (age + t - 20)),",
      "  'healthy -> dead' = sm_r(function(t, age) 0.00051 * exp(0.091 * (age + t - 20))),",
      "  'disabled -> healthy' = function(d) 0.81 * exp(-0.71 * d) + 0.05,",
      paste0(
        "  'disabled -> dead' = sm_cpp('0.0021 * exp(0.081 * (age + t - 20))",
        " * (1 + 0.51 * exp(-d))',"
      ),
      "                              data = 'age')))",
      "cf <- cashflows(ss, premium = cf_state_rate(healthy = function(salary) -0.05 * salary),",
      "  annuity = cf_state_rate(disabled = function(d, salary) (d >= 0.25) * 0.6 * salary))",
      "data <- data.frame(age = c(30, 45, 60, 52), salary = c(4, 5, 6, 4.5))",
      "run <- function() solve_model(model, 'healthy', 3, 12, data = data, cashflows = cf,",
      "                              record_interval = 1, threads = 2)"
    ),
    model_file
  )
  local_compiled()
  withr::local_options(smkov.cpp_cache = file.path(work, "cache"))
  e <- new.env()
  sys.source(model_file, envir = e)
  pkg <- file.path(work, "precomptest")
  expect_message(files <- sm_precompile(pkg, e$run()), "Install the package")
  base <- basename(files)
  expect_true(any(grepl("^sm_pre_k[0-9a-f]+\\.cpp$", base))) # the kernel
  expect_gte(sum(grepl("^sm_pre_[0-9a-f]+\\.cpp$", base)), 4L) # sm_cpp() whole and parts, R parts
  expect_true(file.exists(file.path(pkg, "R", "RcppExports.R")))
  expected <- e$run()

  # the same smkov as this session, for the build and for the child
  libs <- c(lib, .libPaths())
  install <- function(into) {
    out <- withr::with_envvar(
      c(R_LIBS = paste(libs, collapse = .Platform$path.sep)),
      suppressWarnings(system2(
        file.path(R.home("bin"), "R"),
        c(
          "CMD",
          "INSTALL",
          "--no-test-load",
          "--preclean",
          paste0("--library=", shQuote(into)),
          shQuote(pkg)
        ),
        stdout = TRUE,
        stderr = TRUE
      ))
    )
    expect_true(
      is.null(attr(out, "status")) || attr(out, "status") == 0,
      info = paste(out, collapse = "\n")
    )
  }
  # A fresh process with an empty compile cache in which compiling fails: every
  # compiled part and the kernel must come from the package. It solves, then
  # unloads the package with its DLL and loads it again (as devtools::load_all()
  # does) and solves again: what was taken from the old DLL must not be used.
  child <- function(into, tag) {
    empty <- file.path(work, paste0("empty_cache_", tag))
    dir.create(empty)
    result <- file.path(work, paste0("result_", tag, ".rds"))
    script <- file.path(work, paste0("child_", tag, ".R"))
    writeLines(
      c(
        sprintf(".libPaths(%s)", paste(deparse(c(into, libs)), collapse = "")),
        "library(smkov)",
        "builds <- 0L",
        "assignInNamespace('build_module', function(...) {",
        "  builds <<- builds + 1L",
        "  list(ok = FALSE, log = 'no compiler here')",
        "}, 'smkov')",
        sprintf("options(smkov.kernel = 'auto', smkov.cpp_cache = %s)", deparse(empty)),
        "wk <- smkov:::whole_kernel",
        "waiting <- function(ptr, counters = FALSE, wait = FALSE) wk(ptr, counters, wait = TRUE)",
        "assignInNamespace('whole_kernel', waiting, 'smkov')",
        "loadNamespace('precomptest')",
        sprintf("sys.source(%s, envir = environment())", deparse(model_file)),
        "res <- run()",
        "path <- system.file(package = 'precomptest')",
        "unloadNamespace('precomptest')",
        "library.dynam.unload('precomptest', path)",
        "loadNamespace('precomptest')",
        "again <- run()",
        "env <- smkov:::.sm_env",
        "pkg_envs <- lapply(env$precompiled$native$values, function(v) v$pkg$env)",
        "saveRDS(list(res = res, again = again, builds = builds,",
        "             kernels = sum(!vapply(env$fused$values, isFALSE, TRUE)),",
        "             native = length(env$precompiled$native$keys),",
        "             fresh = all(vapply(pkg_envs, identical, TRUE, asNamespace('precomptest')))),",
        sprintf("        %s)", deparse(result))
      ),
      script
    )
    log <- suppressWarnings(system2(
      file.path(R.home("bin"), "Rscript"),
      shQuote(script),
      stdout = TRUE,
      stderr = TRUE
    ))
    expect_true(file.exists(result), info = paste(log, collapse = "\n"))
    got <- readRDS(result)
    expect_identical(got$builds, 0L) # nothing was compiled
    expect_identical(got$kernels, 1L) # and the compiled kernel was used
    # Hardware calibration and the toolchain probe may be stored there; no
    # module source or shared library may be.
    built <- list.files(empty, recursive = TRUE)
    expect_false(any(grepl(paste0("([.]cpp|", .Platform$dynlib.ext, ")$"), built)))
    expect_gte(got$native, 4L)
    expect_true(got$fresh) # after the reload, only the new DLL's code
    for (r in list(got$res, got$again)) {
      expect_equal(r$probability, expected$probability, tolerance = 1e-12)
      expect_equal(r$cashflows, expected$cashflows, tolerance = 1e-12)
    }
  }
  install(lib)
  child(lib, "dispatch")
  # the code every x86-64 CPU runs, without the AVX2 copies, gives the same numbers
  lib_base <- file.path(work, "lib_base")
  dir.create(lib_base)
  for (mk in file.path(pkg, "src", c("Makevars", "Makevars.win"))) {
    x <- readLines(mk)
    writeLines(sub("^PKG_CXXFLAGS =", "PKG_CXXFLAGS = -DSMKOV_NO_DISPATCH", x), mk)
  }
  install(lib_base)
  child(lib_base, "base")

  # sm_precompile() again replaces its files and leaves others alone
  own <- file.path(pkg, "src", "mine.cpp")
  writeLines("// mine", own)
  stale <- file.path(pkg, "src", "sm_pre_0000.cpp")
  writeLines(c(smkov:::.precompile_mark, "// stale"), stale)
  again <- suppressMessages(sm_precompile(pkg, e$run()))
  expect_setequal(basename(again), base[!base %in% c("Makevars", "Makevars.win")])
  expect_true(any(grepl("SMKOV_NO_DISPATCH", readLines(file.path(pkg, "src", "Makevars")))))
  expect_true(file.exists(own))
  expect_false(file.exists(stale))
})
