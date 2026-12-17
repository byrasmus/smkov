# Distribution functions lowered into elementary operations.
# Keep stats argument names so calls with named arguments trace correctly.

trace_any_sym <- function(...) any(vapply(list(...), is_sym, logical(1)))

trace_horner <- function(u, coefs) {
  acc <- coefs[1L]
  for (c in coefs[-1L]) acc <- acc * u + c
  acc
}

trace_check_log <- function(nm, flag) {
  if (!is.logical(flag) || length(flag) != 1L || is.na(flag)) {
    stop(nm, "() log must be scalar logical", call. = FALSE)
  }
}

trace_check_tail_log <- function(nm, lower.tail, log.p) { # nolint: object_name_linter.
  if (!is.logical(lower.tail) || length(lower.tail) != 1L || is.na(lower.tail) ||
      !is.logical(log.p) || length(log.p) != 1L || is.na(log.p)) {
    stop(nm, "() flags must be scalar logical", call. = FALSE)
  }
}

# Shared cumulative-hazard CDF helper for pexp() and pweibull().
trace_haz_cdf <- function(q, hq, lower.tail, log.p) { # nolint: object_name_linter.
  if (lower.tail) {
    if (log.p) {
      trace_masks$ifelse(
        q <= 0, -Inf,
        trace_masks$ifelse(hq > 0.6931471805599453, log1p(-exp(-hq)), log(-expm1(-hq)))
      )
    } else {
      trace_masks$ifelse(q <= 0, 0, -expm1(-hq))
    }
  } else if (log.p) {
    trace_masks$ifelse(q <= 0, 0, -hq)
  } else {
    trace_masks$ifelse(q <= 0, 1, exp(-hq))
  }
}

# Shared -log(survival) helper for qexp() and qweibull().
trace_neg_log_surv <- function(p, lower.tail, log.p) { # nolint: object_name_linter.
  if (log.p) {
    if (lower.tail) -log(-expm1(p)) else -p
  } else {
    if (lower.tail) -log1p(-p) else -log(p)
  }
}

# Cody (1969) Chebyshev rational approximation to erfc(y) for y >= 0 (< 1e-13 rel).
trace_pnorm_std <- function(z, log_p) {
  x <- -z * 0.70710678118654752440
  y <- abs(x)
  y1 <- trace_masks$pmin(y, 0.46875)
  y1_2 <- y1 * y1
  r1 <- 1 - y1 * (
    trace_horner(y1_2, c(0.185777706184603153, 3.1611237438705656, 113.864154151050156, 377.485237685302021, 3209.37758913846947)) /
    trace_horner(y1_2, c(1, 23.6012909523441209, 244.024637934444173, 1282.61652607737228, 2844.23683343917062))
  )
  y2 <- trace_masks$pmin(trace_masks$pmax(y, 0.46875), 4.0)
  ratio2 <- trace_horner(y2, c(2.15311535474403846e-08, 0.564188496988670089, 8.88314979438837594, 66.1191906371416295, 298.635138197400131, 881.95222124176909, 1712.04761263407058, 2051.07837782607147, 1230.33935479799725)) /
    trace_horner(y2, c(1, 15.7449261107098347, 117.693950891312499, 537.181101862009858, 1621.38957456669019, 3290.79923573345963, 4362.61909014324716, 3439.36767414372164, 1230.33935480374942))
  y3 <- trace_masks$pmax(y, 4.0)
  u <- 1 / (y3 * y3)
  ratio3 <- (0.56418958354775628695 - u * (
    trace_horner(u, c(0.0163153871373020978, 0.305326634961232344, 0.360344899949804439, 0.125781726111229246, 0.0160837851487422766, 6.58749161529837803e-04)) /
    trace_horner(u, c(1, 2.56852019228982242, 1.87295284992346047, 0.527905102951428412, 0.0605183413124413191, 2.33520497626869185e-03))
  )) / y3

  r2 <- exp(-y2 * y2) * ratio2
  r3 <- trace_masks$ifelse(y >= 26.543, 0, exp(-y3 * y3) * ratio3)
  pos <- trace_masks$ifelse(y <= 0.46875, r1, trace_masks$ifelse(y <= 4.0, r2, r3))
  if (!log_p) return(0.5 * trace_masks$ifelse(x < 0, 2 - pos, pos))
  log_tail <- trace_masks$ifelse(
    y <= 0.46875, log(0.5 * r1),
    trace_masks$ifelse(y <= 4.0, -y2 * y2 + log(0.5 * ratio2), -y3 * y3 + log(0.5 * ratio3))
  )
  trace_masks$ifelse(x < 0, log1p(-0.5 * pos), log_tail)
}

.trace_mask_distributions <- list(
  plogis = function(q, location = 0, scale = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(q, location, scale)) {
      return(stats::plogis(q, location = location, scale = scale, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("plogis", lower.tail, log.p)
    z <- (q - location) / scale
    if (!lower.tail) z <- -z
    if (log.p) return(trace_masks$ifelse(z < 0, z - log1p(exp(z)), -log1p(exp(-z))))
    e <- exp(-abs(z))
    d <- 1 + e
    trace_masks$ifelse(z >= 0, 1 / d, e / d)
  },
  qlogis = function(p, location = 0, scale = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(p, location, scale)) {
      return(stats::qlogis(p, location = location, scale = scale, lower.tail = lower.tail, log.p = log.p))
    }
    if (!is.logical(lower.tail) || length(lower.tail) != 1L || is.na(lower.tail) ||
        !is.logical(log.p) || length(log.p) != 1L || is.na(log.p) || log.p) {
      stop("qlogis() log.p = TRUE cannot be compiled", call. = FALSE)
    }
    prob <- if (lower.tail) p else 1 - p
    location + scale * log(prob / (1 - prob))
  },
  dlogis = function(x, location = 0, scale = 1, log = FALSE) {
    if (!trace_any_sym(x, location, scale)) {
      return(stats::dlogis(x, location = location, scale = scale, log = log))
    }
    trace_check_log("dlogis", log)
    z <- abs((x - location) / scale)
    em <- exp(-z)
    out <- if (log) -z - log(scale) - 2 * log1p(em) else em / (scale * (1 + em) * (1 + em))
    trace_masks$ifelse(scale > 0, out, NaN)
  },
  dnorm = function(x, mean = 0, sd = 1, log = FALSE) {
    if (!trace_any_sym(x, mean, sd)) {
      return(stats::dnorm(x, mean = mean, sd = sd, log = log))
    }
    trace_check_log("dnorm", log)
    z <- (x - mean) / sd
    lp <- -0.91893853320467274178 - log(sd) - 0.5 * z * z
    trace_masks$ifelse(sd > 0, if (log) lp else exp(lp), NaN)
  },
  dexp = function(x, rate = 1, log = FALSE) {
    if (!trace_any_sym(x, rate)) return(stats::dexp(x, rate = rate, log = log))
    trace_check_log("dexp", log)
    pos <- if (log) log(rate) - rate * x else rate * exp(-rate * x)
    neg_val <- if (log) -Inf else 0
    out <- trace_masks$ifelse(x < 0, neg_val, pos)
    trace_masks$ifelse(rate < 0, NaN, trace_masks$ifelse(rate == 0, neg_val, out))
  },
  pexp = function(q, rate = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(q, rate)) {
      return(stats::pexp(q, rate = rate, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("pexp", lower.tail, log.p)
    out <- trace_haz_cdf(q, rate * trace_masks$pmax(q, 0), lower.tail, log.p)
    trace_masks$ifelse(rate < 0, NaN, out)
  },
  dweibull = function(x, shape, scale = 1, log = FALSE) {
    if (!trace_any_sym(x, shape, scale)) {
      return(stats::dweibull(x, shape = shape, scale = scale, log = log))
    }
    trace_check_log("dweibull", log)
    u <- trace_masks$pmax(x, 0) / scale
    lp <- log(shape / scale) + (shape - 1) * log(u) - u^shape
    at_zero <- if (log) {
      trace_masks$ifelse(shape == 1, -log(scale), trace_masks$ifelse(shape > 1, -Inf, Inf))
    } else {
      trace_masks$ifelse(shape == 1, 1 / scale, trace_masks$ifelse(shape > 1, 0, Inf))
    }
    out <- trace_masks$ifelse(x < 0, if (log) -Inf else 0, trace_masks$ifelse(x == 0, at_zero, if (log) lp else exp(lp)))
    trace_masks$ifelse(shape > 0 & scale > 0, out, NaN)
  },
  pweibull = function(q, shape, scale = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(q, shape, scale)) {
      return(stats::pweibull(q, shape = shape, scale = scale, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("pweibull", lower.tail, log.p)
    out <- trace_haz_cdf(q, (trace_masks$pmax(q, 0) / scale)^shape, lower.tail, log.p)
    trace_masks$ifelse(shape > 0 & scale > 0, out, NaN)
  },
  dlnorm = function(x, meanlog = 0, sdlog = 1, log = FALSE) {
    if (!trace_any_sym(x, meanlog, sdlog)) {
      return(stats::dlnorm(x, meanlog = meanlog, sdlog = sdlog, log = log))
    }
    trace_check_log("dlnorm", log)
    lx <- log(trace_masks$pmax(x, 1e-300))
    z <- (lx - meanlog) / sdlog
    lp <- -lx - log(sdlog) - 0.91893853320467274178 - 0.5 * z * z
    out <- trace_masks$ifelse(x <= 0, if (log) -Inf else 0, if (log) lp else exp(lp))
    trace_masks$ifelse(sdlog > 0, out, NaN)
  },
  pnorm = function(q, mean = 0, sd = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(q, mean, sd)) {
      return(stats::pnorm(q, mean = mean, sd = sd, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("pnorm", lower.tail, log.p)
    z <- (q - mean) / sd
    if (!lower.tail) z <- -z
    trace_masks$ifelse(sd > 0, trace_pnorm_std(z, log.p), NaN)
  },
  plnorm = function(q, meanlog = 0, sdlog = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(q, meanlog, sdlog)) {
      return(stats::plnorm(q, meanlog = meanlog, sdlog = sdlog, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("plnorm", lower.tail, log.p)
    z <- (log(trace_masks$pmax(q, 1e-300)) - meanlog) / sdlog
    if (!lower.tail) z <- -z
    zero_val <- if (lower.tail) (if (log.p) -Inf else 0) else (if (log.p) 0 else 1)
    trace_masks$ifelse(sdlog > 0, trace_masks$ifelse(q <= 0, zero_val, trace_pnorm_std(z, log.p)), NaN)
  },
  qexp = function(p, rate = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(p, rate)) {
      return(stats::qexp(p, rate = rate, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("qexp", lower.tail, log.p)
    nls <- trace_neg_log_surv(p, lower.tail, log.p)
    valid <- (if (log.p) p <= 0 else (p >= 0) & (p <= 1)) & (rate > 0)
    trace_masks$ifelse(valid, nls / rate, NaN)
  },
  qweibull = function(p, shape, scale = 1, lower.tail = TRUE, log.p = FALSE) { # nolint: object_name_linter.
    if (!trace_any_sym(p, shape, scale)) {
      return(stats::qweibull(p, shape = shape, scale = scale, lower.tail = lower.tail, log.p = log.p))
    }
    trace_check_tail_log("qweibull", lower.tail, log.p)
    nls <- trace_neg_log_surv(p, lower.tail, log.p)
    valid <- (if (log.p) p <= 0 else (p >= 0) & (p <= 1)) & (shape > 0) & (scale > 0)
    trace_masks$ifelse(valid, scale * (nls^(1 / shape)), NaN)
  }
)
