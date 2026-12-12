# Passes over the IR. Each takes a
# trace (R/trace.R) and gives a result that can be tested on the text form
# alone. The solve uses the axis sets to place traced factors on tables.

# ---- model graph ------------------------------------------------------------

# Visit expression roots in preparation order. Weights use the table evaluator,
# so module binding can visit intensities and payments without changing weights.
ir_map_roots <- function(model, expr, weight = expr) {
  for (s in seq_along(model$exits)) {
    for (e in seq_along(model$exits[[s]])) {
      model$exits[[s]][[e]]$spec <- expr(model$exits[[s]][[e]]$spec)
    }
  }
  cf <- model$cf
  if (!is.null(cf)) {
    for (i in seq_along(cf$tasks)) {
      cf$tasks[[i]]$spec <- expr(cf$tasks[[i]]$spec)
    }
    for (i in seq_along(cf$atts)) {
      cf$atts[[i]]$weight <- weight(cf$atts[[i]]$weight)
    }
    for (i in seq_along(cf$views)) {
      cf$views[[i]]$weight <- weight(cf$views[[i]]$weight)
    }
    model$cf <- cf
  }
  model
}

# Programs can have the same arithmetic and different run-time bindings.
# Opaque R callbacks share by closure identity. Translated parts can also
# share when their source and every lexical binding match.
ir_same_function <- function(f, g) {
  b <- body(f)
  if (
    !identical(b, body(g), num.eq = FALSE) || !identical(formals(f), formals(g), num.eq = FALSE)
  ) {
    return(FALSE)
  }
  ef <- environment(f)
  eg <- environment(g)
  if (identical(ef, eg)) {
    return(TRUE)
  }
  for (nm in setdiff(all.names(b, unique = TRUE), names(formals(f)))) {
    if (!identical(get0(nm, envir = ef), get0(nm, envir = eg), num.eq = FALSE)) {
      return(FALSE)
    }
  }
  TRUE
}

ir_retain_fields <- function(model) {
  fields <- model$fields
  if (!length(fields)) {
    return(fields)
  }
  inputs <- lapply(model$nodes, function(node) {
    if (node$op == "input") {
      node$input
    } else {
      node$leaf$fn
    }
  })
  dependencies <- function(f) {
    if (is.function(f)) {
      names(formals(f))
    }
  }
  needed <- unique(unlist(lapply(inputs, dependencies), use.names = FALSE))
  if ("..." %in% needed) {
    return(fields)
  }
  live <- intersect(names(fields), needed)
  work <- live
  while (length(work)) {
    dependencies_of_live <- unlist(lapply(fields[work], dependencies), use.names = FALSE)
    work <- setdiff(intersect(names(fields), dependencies_of_live), live)
    live <- c(live, work)
  }
  fields[names(fields) %in% live]
}

# A plain function of derived fields reads the inputs of those fields, which
# are known only once the model is bound. With level(t, age) and decay(d),
# `function(level, decay) 0.004 * level * (1 + 0.8 * decay)` reads time,
# covariates and duration, yet splits into a part on the (individual, time)
# grid and a part on the duration grid. Unsplit, it runs in R at every step.
# Only an intensity or payment that is a single plain function is split
# again, as r_auto() splits one of `t`, `d` and data columns; the parts keep
# R's order of multiplication.
ir_split_fields <- function(model) {
  if (!length(model$fields) || !auto_r_enabled()) {
    return(model)
  }
  keys <- r_field_keys(model$fields)
  if (is.null(keys)) {
    return(model)
  }
  split <- function(spec) {
    if (is.null(spec) || length(spec$terms) != 1L || length(spec$terms[[1L]]) != 1L) {
      return(spec)
    }
    leaf <- spec$terms[[1L]][[1L]]
    fn <- leaf$fn
    if (
      !is.function(fn) ||
        !is.null(leaf$rc) ||
        !is.null(leaf$native) ||
        !is.null(leaf$output) ||
        !is.null(leaf$batch_predict) ||
        isTRUE(attr(fn, "sm_fitted_model", exact = TRUE))
    ) {
      return(spec)
    }
    args <- names(formals(fn)) %||% character()
    own <- keys[intersect(args, names(keys))]
    # Only a function that reads duration and also time or covariates has no
    # table of its own: one of time and covariates is already a two-axis table.
    key <- r_names_key(args, own)
    if (!length(own) || !grepl("d", key, fixed = TRUE) || nchar(key) < 2L) {
      return(spec)
    }
    out <- r_auto(fn, leaf$label, field_keys = own)
    if (is.null(out) || length(spec_leaves(out)) < 2L) {
      return(spec)
    }
    out$label <- spec$label
    out
  }
  ir_map_roots(model, split, identity)
}

ir_bind_model <- function(model, compile = identity, check = invisible, reuse = reuse_enabled()) {
  model <- ir_split_fields(model)
  binding_frame <- environment()
  functions <- new.env(parent = emptyenv())
  # Whether the bound model depends on the model objects alone: no function
  # was compiled or traced for this solve's inputs, none has a check against
  # its data, and functions share a leaf only when they are one object. Only
  # such a model is kept for later solves of the same structure (plan_store()).
  structural <- TRUE
  normalize <- function(spec) {
    if (is.null(spec)) {
      return(NULL)
    }
    spec$terms <- lapply(spec$terms, function(term) {
      lapply(term, function(leaf) {
        fn <- leaf$fn
        if (is.null(fn)) {
          return(leaf)
        }
        sig <- paste0("a:", paste(names(formals(fn)), collapse = ","))
        bucket <- functions[[sig]]
        pure <- isTRUE(leaf$pure)
        for (seen in bucket) {
          if (
            identical(seen$fn, fn, num.eq = FALSE) ||
              (pure && seen$pure && ir_same_function(seen$fn, fn))
          ) {
            if (structural && .sm_address(seen$fn) != .sm_address(fn)) {
              assign("structural", FALSE, envir = binding_frame)
            }
            leaf$uid <- seen$uid
            return(leaf)
          }
        }
        assign(sig, c(bucket, list(list(fn = fn, uid = leaf$uid, pure = pure))), envir = functions)
        leaf
      })
    })
    spec
  }
  # Specs built from one object (a payment in several components, a sum
  # used as an intensity and in a payment) share their `terms` and differ
  # only in their label. A pass over the terms is done once per terms object;
  # each spec keeps its own label.
  by_terms <- function(f) {
    if (!reuse) {
      return(f)
    }
    seen <- new.env(parent = emptyenv())
    function(spec) {
      if (is.null(spec)) {
        return(f(spec))
      }
      key <- .sm_address(spec$terms)
      hit <- seen[[key]]
      if (!is.null(hit)) {
        spec$terms <- hit$out
        return(spec)
      }
      out <- f(spec)
      # the input stays referenced, so its address is not reused in this solve
      assign(key, list(terms = spec$terms, out = out$terms), envir = seen)
      out
    }
  }
  if (reuse) {
    model <- ir_map_roots(model, by_terms(normalize))
  }
  compile_spec <- function(spec) {
    out <- compile(spec)
    if (structural && !is.null(spec) && !identical(out$terms, spec$terms)) {
      assign("structural", FALSE, envir = binding_frame)
    }
    out
  }
  model <- ir_map_roots(model, by_terms(compile_spec), identity)

  nodes <- list()
  node_ids <- new.env(parent = emptyenv())
  intern <- function(key, node) {
    if (reuse) {
      id <- node_ids[[key]]
      if (!is.null(id)) {
        return(id)
      }
    }
    id <- length(nodes) + 1L
    binding_frame$nodes[[id]] <- node
    if (reuse) {
      assign(key, id, envir = node_ids)
    }
    id
  }
  programs <- list()
  program_ids <- new.env(parent = emptyenv())
  bind_factor <- function(leaf) {
    # A trace identifies its arithmetic. The binding also names the selected
    # output, transformation and executable path, and owns the R fallback.
    key <- leaf$ir_key %||% leaf$axis_ir$key
    program <- if (!is.null(key)) {
      id <- program_ids[[key]]
      if (is.null(id)) {
        id <- length(programs) + 1L
        binding_frame$programs[[id]] <- key
        assign(key, id, envir = program_ids)
      }
      id
    } else {
      0L
    }
    mode <- if (!is.null(leaf$native)) {
      "native"
    } else if (!is.null(leaf$axis_ir)) {
      "table"
    } else {
      "R"
    }
    key <- if (!is.null(leaf$value)) {
      paste0("number:", sprintf("%a", leaf$value))
    } else {
      sprintf("%s:%d:%d:%d:%s", mode, program, leaf$uid, leaf$output %||% 0L, leaf$transform)
    }
    intern(key, list(op = "factor", program = program, leaf = leaf))
  }
  bound <- new.env(parent = emptyenv())
  bind_root <- function(spec) {
    if (is.null(spec)) {
      return(NULL)
    }
    key <- if (reuse) {
      .sm_address(spec$terms)
    }
    if (!is.null(key) && !is.null(hit <- bound[[key]])) {
      return(list(id = hit$id, label = spec$label))
    }
    terms <- lapply(spec$terms, function(term) vapply(term, bind_factor, 0L))
    # Keep exact operand order, grouping and multiplicity.
    products <- vapply(
      terms,
      function(args) {
        intern(paste0("product:", paste(args, collapse = ",")), list(op = "product", args = args))
      },
      0L
    )
    id <- intern(paste0("sum:", paste(products, collapse = ",")), list(op = "sum", args = products))
    has_constant <- function(term) {
      all(vapply(term, function(leaf) !is.null(leaf$value), TRUE))
    }
    if (is.null(nodes[[id]]$constant) && all(vapply(spec$terms, has_constant, TRUE))) {
      binding_frame$nodes[[id]]$constant <- list(
        terms = lapply(spec$terms, function(term) {
          lapply(term, function(leaf) {
            list(v = as.numeric(leaf$value), dyn = -1L, sb = 0, sn = 0, sk = 0)
          })
        })
      )
    }
    if (!is.null(key)) {
      assign(key, list(terms = spec$terms, id = id), envir = bound)
    }
    list(id = id, label = spec$label)
  }
  model <- ir_map_roots(
    model,
    function(spec) {
      if (
        structural &&
          !is.null(spec) &&
          any(vapply(
            unlist(spec$terms, recursive = FALSE),
            function(leaf) !is.null(leaf$split),
            TRUE
          ))
      ) {
        assign("structural", FALSE, envir = binding_frame)
      }
      check(spec)
      bind_root(spec)
    },
    bind_root
  )
  event_nodes <- integer()
  bind_input <- function(value, key) {
    if (!is.function(value)) {
      return(intern(key, list(op = "input", input = value)))
    }
    if (reuse) {
      for (id in event_nodes) {
        if (identical(nodes[[id]]$input, value, num.eq = FALSE)) {
          return(id)
        }
      }
    }
    id <- intern(paste0("input:", length(nodes) + 1L), list(op = "input", input = value))
    assign("event_nodes", c(event_nodes, id), envir = binding_frame)
    id
  }
  for (i in seq_along(model$cf$tasks)) {
    task <- model$cf$tasks[[i]]
    if (task$kind == "scheduled_event") {
      task$input <- bind_input(task$when, paste0("when:", task$when_key))
    } else if (task$kind == "duration_event") {
      task$input <- bind_input(task$at, paste0("at:", task$at_key))
    }
    task[c("when", "when_key", "at", "at_key")] <- NULL
    model$cf$tasks[[i]] <- task
  }
  model$nodes <- nodes
  model$programs <- programs
  model$fields <- ir_retain_fields(model)
  model$structural <- structural
  # what the engine reads of the bound model, made once (answer_graph())
  model$cache <- new.env(parent = emptyenv())
  model
}

ir_factor_axes <- function(leaf, ctx, ev, meta = leaf_meta(leaf, ev)) {
  if (!is.null(leaf$native)) {
    return(native_dims(leaf, ctx))
  }
  fn_dims(leaf$fn, ctx, ev, leaf$label %||% "Function", meta$args)
}

# Project operation inputs on the axes of this use. Read the source IR even
# when a dependency is supplied by a staged table in the emitted code.
ir_context_axes <- function(nodes, ctx, columns, fields = NULL) {
  lapply(nodes$inputs, function(x) {
    dims <- c(
      if (any(x %in% columns)) {
        "b"
      },
      if ("t" %in% x) {
        ctx$t$dims
      },
      if ("d" %in% x) {
        ctx$d$dims
      },
      unlist(fields[x], use.names = FALSE)
    )
    intersect(.dims_all, dims)
  })
}

# First active step of each distinct duration (smkov::ir::duration_arrivals()).
# Keeping the signs of zero separate matches the row evaluator's comparison
# of numerical inputs.
ir_duration_arrivals <- function(values, steps) {
  .sm_ir_duration_arrivals(as.numeric(values), as.integer(steps))
}

ir_table_required <- function(nodes, ctx, columns, duration_axis = "k", fields = NULL) {
  if (isTRUE(nodes$conditional)) {
    return(rep(NA_real_, length(nodes$node)))
  }
  sizes <- ctx$sizes
  if (identical(ctx$d$dims, duration_axis)) {
    values <- ctx$d$v
    sizes[[duration_axis]] <- length(ir_duration_arrivals(values, rep.int(1L, length(values))))
  }
  vapply(ir_context_axes(nodes, ctx, columns, fields), function(a) prod(sizes[a]), 0)
}

ir_register_row <- function(counter, leaf, ctx, ev, recompute = 0L) {
  # Contexts of the same leaf share bindings. The midpoint time and person
  # axes are common to the batch, while duration limits can differ by use.
  key <- counter$key
  entry <- ev$ir_rows[[key]] %||% counter
  label <- leaf$owner %||% leaf$label %||% "function"
  bits <- bitwOr(entry$recompute %||% 0L, as.integer(recompute))
  if (!label %in% entry$leaves || !identical(bits, entry$recompute)) {
    entry$leaves <- union(entry$leaves, label)
    entry$recompute <- bits
    ev$ir_rows[[key]] <- entry
  }
  uid <- as.character(leaf$uid)
  uses <- entry$uses[[uid]]
  if (is.null(uses[[ctx$id]])) {
    entry$uses[[uid]][[ctx$id]] <- list(
      axes = ir_context_axes(counter$nodes, ctx, names(ev$data)),
      duration = ctx$d$v
    )
    ev$ir_rows[[key]] <- entry
  }
}

# Cardinality of the coordinate projection on the active prefixes. This is
# independent of row calls, padding and cache hits. Within one binding take
# the union of the duration grids. Between bindings, the largest individual
# bound is conservative even when different bindings would need more work.
ir_row_required <- function(modules, grid, individuals) {
  lapply(modules, function(m) {
    if (isTRUE(m$nodes$conditional)) {
      m$required <- rep(NA_real_, length(m$nodes$node))
      m$uses <- NULL
      return(m)
    }
    first <- c(
      seq_len(grid$Kr),
      if (grid$has_tail) {
        1L
      }
    )
    estimates <- lapply(m$uses, function(uses) {
      durations <- unlist(lapply(uses, `[[`, "duration"), use.names = FALSE)
      arrivals <- ir_duration_arrivals(durations, rep.int(first, length(uses)))
      vapply(
        uses[[1L]]$axes,
        function(a) {
          b <- if ("b" %in% a) {
            individuals
          } else {
            1
          }
          time <- "n" %in% a
          if ("k" %in% a) {
            if (time) {
              b * sum(grid$N + 1 - arrivals)
            } else {
              b * length(arrivals)
            }
          } else if (time) {
            b * grid$N
          } else {
            b
          }
        },
        0
      )
    })
    m$required <- Reduce(pmax, estimates)
    m$uses <- NULL
    m
  })
}

# Number of operations and operands that need code (smkov::ir::size()).
ir_size <- function(tr) .sm_ir_size(ir_graph_data(tr$g), tr$out)
