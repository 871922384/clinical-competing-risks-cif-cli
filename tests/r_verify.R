#!/usr/bin/env Rscript
# ==========================================================================
# tests/r_verify.R -- independent R 4.6.1 reference values for clinical-cif
#
#   Rscript tests/r_verify.R [data/demo_competing_risks.csv]
#
# Emits one "KEY = value" line per quantity with 17 significant digits; the
# Python suite (tests/test_r_verify.py) parses them and requires agreement to
# <= 1e-8 for three estimators:
#
#   Aalen-Johansen CIF   survival::survfit(Surv(time, factor(status)) ~ group,
#                        conf.type = "log-log"); pstate, std.err, lower, upper
#                        are the Aalen (1978) influence-function SE and the
#                        complementary log-log limits.
#   Gray (1988) test     cmprsk::cuminc when installed; otherwise an exact
#                        base-R implementation of Gray's score/covariance
#                        recursion (the crstm.f algorithm) so the check runs
#                        on a stock R with only recommended packages.
#   Fine-Gray sHR        survival::finegray + coxph(weight = fgwt,
#                        ties = "breslow"); model-based (naive) SE.  A manual
#                        inverse-probability-of-censoring expansion is used if
#                        finegray() is unavailable.
#
# Only base R plus recommended survival is required; cmprsk is optional.
# ==========================================================================

suppressPackageStartupMessages(library(survival))

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "data/demo_competing_risks.csv"
data <- read.csv(path, stringsAsFactors = FALSE)
data$group <- factor(data$group)
landmarks <- c(12, 24, 36)

emit <- function(key, value) {
  if (length(value) == 0 || is.na(value)) {
    cat(sprintf("%s = NA\n", key))
  } else if (is.numeric(value)) {
    cat(sprintf("%s = %.17g\n", key, value))
  } else {
    cat(sprintf("%s = %s\n", key, value))
  }
}

# --------------------------------------------------------------------------
# 1. Aalen-Johansen CIF: point estimate, influence-function SE, log-log CI.
# --------------------------------------------------------------------------
fit <- survfit(Surv(time, factor(status)) ~ group, data = data, conf.type = "log-log")
sm <- summary(fit, times = landmarks, extend = TRUE)
labels <- levels(data$group)

for (tag in labels) {
  keep <- sm$strata == paste0("group=", tag)
  for (j in seq_along(landmarks)) {
    t <- landmarks[j]
    prefix <- sprintf("AJ_%s_T%d", tag, t)
    emit(sprintf("%s_CIF", prefix), sm$pstate[keep, 2][j])
    emit(sprintf("%s_SE", prefix), sm$std.err[keep, 2][j])
    emit(sprintf("%s_LCL", prefix), sm$lower[keep, 2][j])
    emit(sprintf("%s_UCL", prefix), sm$upper[keep, 2][j])
    emit(sprintf("%s_NRISK", prefix), sm$n.risk[keep][j])
  }
}

fit_all <- survfit(Surv(time, factor(status)) ~ 1, data = data, conf.type = "log-log")
sma <- summary(fit_all, times = landmarks, extend = TRUE)
for (j in seq_along(landmarks)) {
  t <- landmarks[j]
  emit(sprintf("AJ_ALL_T%d_C1", t), sma$pstate[j, 2])
  emit(sprintf("AJ_ALL_T%d_C2", t), sma$pstate[j, 3])
  emit(sprintf("AJ_ALL_T%d_S", t), sma$pstate[j, 1])
  emit(sprintf("AJ_ALL_T%d_SE1", t), sma$std.err[j, 2])
}

# --------------------------------------------------------------------------
# 2. Gray (1988) K-sample test.
# --------------------------------------------------------------------------
gray_base <- function(time, status, group, cause = 1) {
  # Exact port of Gray's crstm.f score/covariance recursion, 0-indexed
  # groups internally.  0 = censored, 1 = cause of interest, 2 = competing.
  code <- ifelse(status == 0, 0L, ifelse(status == cause, 1L, 2L))
  labels <- sort(unique(group))
  ng <- length(labels)
  g <- match(group, labels) - 1L
  ord <- order(time)
  time <- time[ord]; code <- code[ord]; g <- g[ord]
  n <- length(time); ng1 <- ng - 1L
  rho <- 0

  rs <- tabulate(g + 1L, nbins = ng)
  s <- numeric(ng1)
  v <- matrix(0, ng1, ng1)
  f1m <- numeric(ng); f1 <- numeric(ng)
  skmm <- rep(1, ng); skm <- rep(1, ng)
  v3 <- numeric(ng)
  v2 <- matrix(0, ng1, ng)
  cc <- matrix(0, ng, ng)
  fm <- 0; f <- 0

  ll <- 1L
  while (ll <= n) {
    lu <- ll
    while (lu + 1L <= n && time[lu + 1L] == time[ll]) lu <- lu + 1L

    d <- matrix(0L, 3, ng)
    for (i in ll:lu) d[code[i] + 1L, g[i] + 1L] <- d[code[i] + 1L, g[i] + 1L] + 1L
    nd1 <- sum(d[2, ]); nd2 <- sum(d[3, ])

    if (!(nd1 == 0 && nd2 == 0)) {
      tr <- 0; tq <- 0
      for (i in seq_len(ng)) {
        if (rs[i] <= 0) next
        td <- d[2, i] + d[3, i]
        skm[i] <- skmm[i] * (rs[i] - td) / rs[i]
        f1[i] <- f1m[i] + skmm[i] * d[2, i] / rs[i]
        tr <- tr + rs[i] / skmm[i]
        tq <- tq + rs[i] * (1 - f1m[i]) / skmm[i]
      }
      f <- fm + nd1 / tr
      fb <- (1 - fm)^rho

      a <- matrix(0, ng, ng)
      for (i in seq_len(ng)) {
        if (rs[i] <= 0) next
        t1 <- rs[i] / skmm[i]
        a[i, i] <- fb * t1 * (1 - t1 / tr)
        if (a[i, i] != 0) cc[i, i] <- cc[i, i] + a[i, i] * nd1 / (tr * (1 - fm))
        if (i < ng) for (j in (i + 1L):ng) {
          if (rs[j] <= 0) next
          a[i, j] <- -fb * t1 * rs[j] / (skmm[j] * tr)
          if (a[i, j] != 0) cc[i, j] <- cc[i, j] + a[i, j] * nd1 / (tr * (1 - fm))
        }
      }
      if (ng > 1) for (i in 2:ng) for (j in seq_len(i - 1L)) {
        a[i, j] <- a[j, i]; cc[i, j] <- cc[j, i]
      }

      for (i in seq_len(ng1)) {
        if (rs[i] <= 0) next
        s[i] <- s[i] + fb * (d[2, i] - nd1 * rs[i] * (1 - f1m[i]) / (skmm[i] * tq))
      }

      if (nd1 > 0) {
        for (k in seq_len(ng)) {
          if (rs[k] <= 0) next
          t4 <- if (skm[k] > 0) 1 - (1 - f) / skm[k] else 1
          t5 <- 1
          if (nd1 > 1) {
            denom <- tr * skmm[k] - 1
            if (denom != 0) t5 <- 1 - (nd1 - 1) / denom
          }
          t3 <- t5 * skmm[k] * nd1 / (tr * rs[k])
          v3[k] <- v3[k] + t4 * t4 * t3
          for (i in seq_len(ng1)) {
            t1 <- a[i, k] - t4 * cc[i, k]
            v2[i, k] <- v2[i, k] + t1 * t4 * t3
            for (j in seq_len(i)) {
              t2 <- a[j, k] - t4 * cc[j, k]
              v[i, j] <- v[i, j] + t1 * t2 * t3
            }
          }
        }
      }

      if (nd2 > 0) {
        for (k in seq_len(ng)) {
          if (skm[k] <= 0 || d[3, k] <= 0) next
          t4 <- (1 - f) / skm[k]
          t5 <- if (d[3, k] > 1) 1 - (d[3, k] - 1) / (rs[k] - 1) else 1
          t6 <- rs[k]
          t3 <- t5 * (skmm[k]^2) * d[3, k] / (t6^2)
          v3[k] <- v3[k] + t4 * t4 * t3
          for (i in seq_len(ng1)) {
            t1 <- t4 * cc[i, k]
            v2[i, k] <- v2[i, k] - t1 * t4 * t3
            for (j in seq_len(i)) {
              t2 <- t4 * cc[j, k]
              v[i, j] <- v[i, j] + t1 * t2 * t3
            }
          }
        }
      }
    }

    if (lu >= n) break
    for (i in ll:lu) rs[g[i] + 1L] <- rs[g[i] + 1L] - 1L
    fm <- f
    f1m <- f1
    skmm <- skm
    ll <- lu + 1L
  }

  for (i in seq_len(ng1)) for (j in seq_len(i)) for (k in seq_len(ng)) {
    v[i, j] <- v[i, j] + cc[i, k] * cc[j, k] * v3[k] +
      cc[i, k] * v2[j, k] + cc[j, k] * v2[i, k]
  }
  if (ng1 > 1) for (i in 2:ng1) for (j in seq_len(i - 1L)) v[j, i] <- v[i, j]

  stat <- as.numeric(t(s) %*% solve(v, s))
  list(statistic = stat, df = ng1, pvalue = pchisq(stat, ng1, lower.tail = FALSE),
       scores = s, covariance = v)
}

if (requireNamespace("cmprsk", quietly = TRUE)) {
  ci <- cmprsk::cuminc(data$time, data$status, data$group)
  emit("GRAY_SOURCE", "cmprsk")
  emit("GRAY_STAT", ci$Tests[1, "stat"])
  emit("GRAY_P", ci$Tests[1, "pv"])
  emit("GRAY_DF", 1)
} else {
  gb <- gray_base(data$time, data$status, as.character(data$group), cause = 1)
  emit("GRAY_SOURCE", "base")
  emit("GRAY_STAT", gb$statistic)
  emit("GRAY_P", gb$pvalue)
  emit("GRAY_DF", gb$df)
  for (i in seq_along(gb$scores)) emit(sprintf("GRAY_SCORE_%d", i), gb$scores[i])
}

# --------------------------------------------------------------------------
# 3. Cause-specific Cox (competing events censored).
# --------------------------------------------------------------------------
cs <- coxph(Surv(time, status == 1) ~ age + biomarker, data = data, ties = "breslow")
for (term in c("age", "biomarker")) {
  key <- toupper(term)
  emit(sprintf("COX_%s_BETA", key), unname(coef(cs)[term]))
  emit(sprintf("COX_%s_SE", key), unname(sqrt(diag(vcov(cs)))[term]))
}

# --------------------------------------------------------------------------
# 4. Fine-Gray subdistribution hazard with IPCW.
# --------------------------------------------------------------------------
terms <- c("age", "biomarker")
if ("finegray" %in% getNamespaceExports("survival")) {
  fgdata <- finegray(Surv(time, factor(status)) ~ age + biomarker, data = data, etype = 1)
  fg <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age + biomarker,
              data = fgdata, weight = fgwt, ties = "breslow")
  emit("FG_SOURCE", "finegray")
} else {
  # Manual IPCW expansion: censoring KM with the finegray tie convention,
  # then one weighted row per subject-interval ending in a cause-1 event.
  Gfun <- function(t) {
    ct <- sort(unique(data$time[data$status == 0]))
    g <- 1
    for (x in ct) {
      if (x >= t) break
      dc <- sum(data$time == x & data$status == 0)
      nr <- sum(data$time >= x)
      if (nr > 0) g <- g * (1 - dc / nr)
    }
    max(g, 1e-12)
  }
  rows <- list()
  ev <- which(data$status == 1)
  for (i in seq_along(ev)) {
    idx <- ev[i]
    ti <- data$time[idx]
    subj <- which(data$time < ti | (data$time >= ti))
    for (j in subj) {
      w <- 1
      if (data$time[j] < ti) {
        if (data$status[j] %in% c(0, 1)) next
        w <- Gfun(ti) / Gfun(data$time[j])
      }
      rows[[length(rows) + 1L]] <- data.frame(
        fgstart = if (j == subj[1]) 0 else ti, fgstop = ti,
        fgstatus = as.integer(j == idx), fgwt = w,
        age = data$age[j], biomarker = data$biomarker[j]
      )
    }
  }
  fgdata <- do.call(rbind, rows)
  fg <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age + biomarker,
              data = fgdata, weight = fgwt, ties = "breslow")
  emit("FG_SOURCE", "manual-ipcw")
}
nse <- unname(sqrt(diag(fg$naive.var)))
for (i in seq_along(terms)) {
  term <- terms[i]
  key <- toupper(term)
  emit(sprintf("FG_%s_BETA", key), unname(coef(fg)[term]))
  emit(sprintf("FG_%s_SE", key), nse[i])
  emit(sprintf("FG_%s_HR", key), unname(exp(coef(fg)[term])))
}

# --------------------------------------------------------------------------
# 5. Log-rank on the cause-specific indicator (Gray's degenerate case).
# --------------------------------------------------------------------------
lr <- survdiff(Surv(time, status == 1) ~ group, data = data, rho = 0)
emit("LOGRANK_NC_CHISQ", unname(lr$chisq))

emit("R_VERSION", paste(R.version$major, R.version$minor, sep = "."))
emit("SURVIVAL_VERSION", as.character(packageVersion("survival")))
cat("DONE\n")
