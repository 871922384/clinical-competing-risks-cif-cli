#!/usr/bin/env Rscript
# --------------------------------------------------------------------------
# Cross-check cif-calc against R 4.6.1's recommended `survival` package.
#
#   Rscript examples/r_competing_risks_cross_check.R [data/demo_competing_risks.csv]
#
# Every line is "key = value" with 15 significant digits so the Python test
# suite can parse and assert agreement.  Only base R + the recommended
# `survival` package are used, so this runs on a stock R 4.6.1 with no CRAN
# installs:
#
#   survfit(Surv(time, factor(status)) ~ group, conf.type = "log-log")
#        multi-state Aalen-Johansen CIF, Aalen influence-function SE and
#        log-log 95% CI for each cause and group.
#   coxph(Surv(time, status == 1) ~ age + biomarker, ties = "breslow")
#        cause-specific Cox (competing events censored).
#   finegray(...) + coxph(..., weight = fgwt, ties = "breslow")
#        Fine-Gray (1999) subdistribution hazard model; `naive.var` is the
#        model-based (weighted information) variance.
#   survdiff(Surv(time, status == 1) ~ group)
#        log-rank on the cause-specific indicator.  Recoding competing events
#        to censored gives a no-competing data set on which Gray's test is
#        exactly the log-rank test; the Python suite compares against this
#        value (LOGRANK_NC_CHISQ).
# --------------------------------------------------------------------------

suppressPackageStartupMessages(library(survival))

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "data/demo_competing_risks.csv"
data <- read.csv(path, stringsAsFactors = FALSE)
data$group <- factor(data$group)

emit <- function(key, value) {
  if (length(value) == 0 || is.na(value)) {
    cat(sprintf("%s = NA\n", key))
  } else if (is.numeric(value)) {
    cat(sprintf("%s = %.15g\n", key, value))
  } else {
    cat(sprintf("%s = %s\n", key, value))
  }
}

landmarks <- c(12, 24, 36)

# ---- Aalen-Johansen CIF by group -----------------------------------------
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

# ---- Pooled Aalen-Johansen for the stacked panel -------------------------
fit_all <- survfit(Surv(time, factor(status)) ~ 1, data = data, conf.type = "log-log")
sma <- summary(fit_all, times = landmarks, extend = TRUE)
for (j in seq_along(landmarks)) {
  t <- landmarks[j]
  emit(sprintf("AJ_ALL_T%d_C1", t), sma$pstate[j, 2])
  emit(sprintf("AJ_ALL_T%d_C2", t), sma$pstate[j, 3])
  emit(sprintf("AJ_ALL_T%d_S", t), sma$pstate[j, 1])
}

# ---- Cause-specific Cox --------------------------------------------------
cs <- coxph(Surv(time, status == 1) ~ age + biomarker, data = data, ties = "breslow")
for (term in c("age", "biomarker")) {
  key <- toupper(term)
  emit(sprintf("COX_%s_BETA", key), coef(cs)[term])
  emit(sprintf("COX_%s_SE", key), sqrt(diag(vcov(cs)))[term])
}

# ---- Fine-Gray subdistribution hazard ------------------------------------
fgdata <- finegray(Surv(time, factor(status)) ~ age + biomarker, data = data, etype = 1)
fg <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age + biomarker,
            data = fgdata, weight = fgwt, ties = "breslow")
nse <- unname(sqrt(diag(fg$naive.var)))
terms <- c("age", "biomarker")
for (i in seq_along(terms)) {
  term <- terms[i]
  key <- toupper(term)
  emit(sprintf("FG_%s_BETA", key), unname(coef(fg)[term]))
  emit(sprintf("FG_%s_SE", key), nse[i])
}

# ---- Log-rank on the cause-specific indicator (Gray reduction target) ----
lr <- survdiff(Surv(time, status == 1) ~ group, data = data, rho = 0)
emit("LOGRANK_NC_CHISQ", unname(lr$chisq))
emit("LOGRANK_NC_OBS", paste(sprintf("%.15g", lr$obs), collapse = ","))
emit("LOGRANK_NC_EXP", paste(sprintf("%.15g", lr$exp), collapse = ","))

emit("R_VERSION", paste(R.version$major, R.version$minor, sep = "."))
emit("SURVIVAL_VERSION", as.character(packageVersion("survival")))
cat("DONE\n")
