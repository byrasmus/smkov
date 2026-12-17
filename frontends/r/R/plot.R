#' Plot a solve
#'
#' Draws the expected number of individuals in each state over time, or a
#' streamed cashflow view's payments per recording interval, summed over the
#' portfolio (or for one individual). Uses base graphics and returns the
#' plotted table invisibly, so the same numbers can be reused.
#'
#' @param x An `sm_result` from [solve_model()].
#' @param what `"probability"` or `"cashflows"`. By default the probability
#'   output when the solve recorded a time x individual x state array (as
#'   from [prob_state()]), otherwise the cashflows.
#' @param view For `what = "cashflows"`: the name of one streamed view
#'   (`cumulate = FALSE`). By default the first streamed view.
#' @param individual `NULL` to sum over the portfolio, or the position (or
#'   `id`) of one individual.
#' @param weights As in [summary.sm_result()]: one number or one number per
#'   individual, used when summing over the portfolio.
#' @param ... Further graphical parameters passed to [graphics::matplot()],
#'   e.g. `main`, `col` or `lty`.
#' @return The plotted values, invisibly: a matrix with one column per state
#'   (or component) and one row per time (or interval end).
#' @examples
#' ss <- state_space(c("alive", "dead"), "alive -> dead")
#' m <- build_model(ss, transitions = list("alive -> dead" = 0.1))
#' cf <- cashflows(ss, pension = cf_state_rate(alive = 1000))
#' res <- solve_model(m, "alive", horizon = 10, steps_per_unit = 12, record_interval = 1,
#'                    data = data.frame(age = c(60, 70)), cashflows = cf, threads = 1)
#' plot(res)                                   # expected number in each state
#' plot(res, what = "cashflows")               # pension paid per year
#' @export
plot.sm_result <- function(x, what = NULL, view = NULL, individual = NULL, weights = NULL, ...) {
  n <- result_size(x)
  if (is.null(what)) {
    p <- x$probability
    what <- if (is.array(p) && length(dim(p)) == 3L) {
      "probability"
    } else {
      "cashflows"
    }
  }
  what <- result_what(x, what)
  w <- check_weights(weights, n)
  j <- plot_individual(x, individual, n)
  if (!is.null(j) && !is.null(w)) {
    sm_abort("`weights` applies to the portfolio; leave it out with `individual`.")
  }
  if (what == "probability") {
    p <- x$probability
    if (!is.array(p) || length(dim(p)) != 3L) {
      sm_abort(
        "plot() needs a time x individual x state probability array (prob_state() or ",
        "prob_density_marginal()); use `what = \"cashflows\"` or as.data.frame()."
      )
    }
    y <- if (is.null(j)) {
      portfolio_occupancy(p, w)
    } else {
      matrix(p[, j, ], dim(p)[1L], dim(p)[3L])
    }
    dimnames(y) <- list(as.character(x$times), x$states)
    ylab <- if (is.null(j)) {
      "expected number in state"
    } else {
      "probability"
    }
    plot_lines(x$times, y, xlab = "time", ylab = ylab, ...)
    return(invisible(y))
  }
  views <- result_views(x, view)
  streamed <- Filter(function(vn) is.matrix(result_leaves(x, vn)[[1L]]), views)
  if (!length(streamed)) {
    sm_abort(
      if (is.null(view)) {
        "The solve has no streamed cashflow view"
      } else {
        paste0("View '", view[1L], "' is cumulated")
      },
      "; plot() draws payments per interval. Use a view with `cumulate = FALSE`, ",
      "or summary() for cumulated totals."
    )
  }
  if (!is.null(view) && length(view) != 1L) {
    sm_abort("`view` must name one view.")
  }
  vn <- streamed[[1L]]
  leaves <- result_leaves(x, vn)
  y <- vapply(
    leaves,
    function(v) {
      if (is.null(j)) {
        portfolio_values(v, w)
      } else {
        unname(v[, j])
      }
    },
    numeric(length(x$times) - 1L)
  )
  y <- matrix(y, ncol = length(leaves), dimnames = list(as.character(x$times[-1L]), names(leaves)))
  plot_lines(x$times[-1L], y, xlab = "end of interval", ylab = paste0("payments (", vn, ")"), ...)
  invisible(y)
}

plot_individual <- function(x, individual, n) {
  if (is.null(individual)) {
    return(NULL)
  }
  if (length(individual) != 1L || is.na(individual)) {
    sm_abort("`individual` must be one position or id.")
  }
  if (
    is.numeric(individual) && individual == round(individual) && individual >= 1 && individual <= n
  ) {
    return(as.integer(individual))
  }
  ids <- plot_ids(x)
  j <- match(as.character(individual), ids)
  if (is.na(j)) {
    sm_abort("`individual` must be a position from 1 to ", n, " or one of the result's ids.")
  }
  j
}

# The individual ids of a result, from whichever output carries them.
plot_ids <- function(x) {
  p <- x$probability
  if (is.array(p) && length(dim(p)) >= 2L && !is.null(dimnames(p)[[2L]])) {
    return(dimnames(p)[[2L]])
  }
  for (vn in names(x$cashflows)) {
    v <- result_leaves(x, vn)[[1L]]
    ids <- if (is.matrix(v)) {
      colnames(v)
    } else {
      names(v)
    }
    if (!is.null(ids)) {
      return(ids)
    }
  }
  character()
}

plot_lines <- function(t, y, xlab, ylab, ...) {
  args <- list(...)
  k <- ncol(y)
  col <- args$col %||% seq_len(k)
  lty <- args$lty %||% 1L
  defaults <- list(x = t, y = y, type = "l", lty = lty, col = col, xlab = xlab, ylab = ylab)
  do.call(graphics::matplot, c(defaults[setdiff(names(defaults), names(args))], args))
  if (k > 1L) {
    graphics::legend(
      "topright",
      legend = colnames(y),
      col = rep_len(col, k),
      lty = rep_len(lty, k),
      bty = "n",
      cex = 0.8
    )
  }
  invisible()
}
