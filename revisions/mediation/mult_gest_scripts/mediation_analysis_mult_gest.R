#!/usr/bin/env Rscript
#
# PRS -> LF -> PTB causal mediation analysis.
#
# Variant of mediation_analysis.R: rank fixed at 33, reads/writes
# results/rank_33_mult_gest/, and adds 'multiple_gestation' (1 = multiple
# gestation, 0 = singleton/referent) to basec alongside the PCs/age/ehr_length
# confounders. See eval_mediation_mult_gest.py for how that column is built.
#
# Replaces the outcome-stratified PRS x LF analysis (collider bias: stratifying
# on preg_type conditions on PTB) with mediation that never conditions on the
# outcome. PTB appears only as the LHS of the outcome regression.
#
# Causal model: PRS (X, germline, fixed at conception) -> LF (M, antepartum-only
# EHR latent factor) -> PTB (Y, binary outcome / collider), plus a direct
# PRS -> PTB arrow. C = measured LF-PTB confounders (PCs, age at delivery, EHR
# length as a care-access proxy, multiple_gestation; no SES/insurance/
# comorbidity-index data exists for this cohort -- see
# results/rank_33_mult_gest/data_prep_provenance.json).
#
# Pipeline per (PRS, LF) pair:
#   Step 0 (gate): LF ~ PRS + basec (linear, no PTB). BH-FDR across the full
#     grid. Pairs with a null a-path (FDR p >= ALPHA) are not decomposed.
#   Steps 1-2: CMAverse::cmest on gated-in pairs. Mediator model LF ~ PRS +
#     basec; outcome model logit P(PTB) ~ PRS + LF + PRS:LF + basec (EMint =
#     TRUE). Extract NDE (Rpnde), NIE (Rtnie), TE (Rte), proportion mediated
#     (pm), each with bootstrap 95% CI and p-value.
#   Step 3: E-value on the NIE via EValue::evalues.OR(rare = FALSE) -- the
#   analytic sample is ~39% PTB (incidental sample composition, not the ~10%
#   population rate; confirmed with the analyst), so the outcome is not rare
#   and OR is not treated directly as RR.
#   Step 4: negative control -- same Steps 0-3 on a permuted LF (no plausible
#     PTB path by construction). Reported separately; a positive result here
#     would mean the pipeline manufactures signal.
#
# Multiple testing: BH-FDR is computed separately for a-path p-values (gates
# Steps 1-3) and for NIE p-values, each reported raw and adjusted.
#
# Outputs (results/rank_33_mult_gest/): apath_results.csv, mediation_results.csv,
# evalue_results.csv, negative_control_results.csv, README.md.
#
# Usage: Rscript mediation_analysis_mult_gest.R [nboot] [n_cores]
#   nboot    bootstrap replicates per cmest fit (default 1000; ~30s/pair @ n=2275;
#            rank_33's own run used nboot=10000 -- pass 10000 to match it)
#   n_cores  parallel workers across pairs, mclapply/fork-based (default 3)

suppressMessages({
  library(CMAverse)
  library(EValue)
  library(parallel)
})

# ---- CONFIG ----------------------------------------------------------------

MEDIATION_DIR <- "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/mediation"

PC_COLS <- paste0("PC", 1:15)
C_COLS  <- c("age_at_delivery_years", "ehr_length", "multiple_gestation")
BASEC   <- c(PC_COLS, C_COLS)

ALPHA_FDR <- 0.05
SEED      <- 20260706

# This variant always targets rank 33 + the multiple_gestation covariate --
# not CLI-configurable like mediation_analysis.R (results/rank_33_mult_gest/
# doesn't fit the rank_<N> folder-naming convention used elsewhere).
RANK <- 33L

cli_args <- commandArgs(trailingOnly = TRUE)
NBOOT    <- if (length(cli_args) >= 1) as.integer(cli_args[1]) else 1000L
N_CORES  <- if (length(cli_args) >= 2) as.integer(cli_args[2]) else 3L

# as.integer() on a non-numeric string returns NA with only a warning, not an
# error -- guard explicitly so a bad arg fails loudly instead of silently
# resolving to a "rank_NA" path later.
if (is.na(NBOOT)) stop(sprintf("nboot must be an integer (got '%s')", cli_args[1]))
if (is.na(N_CORES)) stop(sprintf("n_cores must be an integer (got '%s')", cli_args[2]))

INPUT_CSV  <- file.path(MEDIATION_DIR, "results", "rank_33_mult_gest", "mediation_input.csv")
OUTPUT_DIR <- file.path(MEDIATION_DIR, "results", "rank_33_mult_gest")

if (!file.exists(INPUT_CSV)) {
  stop(sprintf("Input not found: %s\nRun 'python3 eval_mediation_mult_gest.py' first.",
               INPUT_CSV))
}
# write.csv()/writeLines() do not create missing directories the way Python's
# Path.mkdir does -- create it explicitly so this script is robust standalone.
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

set.seed(SEED)

cat(sprintf("[%s] Starting mediation pipeline: rank=%d, nboot=%d, n_cores=%d\n",
            Sys.time(), RANK, NBOOT, N_CORES))

# ---- LOAD DATA ---------------------------------------------------------

df <- read.csv(INPUT_CSV, stringsAsFactors = FALSE)

prs_cols    <- grep("^PRS_", names(df), value = TRUE)
lf_cols     <- grep("^LF[0-9]+$", names(df), value = TRUE)
negctrl_col <- "LF_negctrl_permuted"
stopifnot(all(c(BASEC, "PTB", prs_cols, lf_cols, negctrl_col) %in% names(df)))

n_final <- nrow(df)
ptb_prevalence <- mean(df$PTB)

cat(sprintf("N = %d, PTB prevalence = %.3f, PRS = %d, LF = %d\n",
            n_final, ptb_prevalence, length(prs_cols), length(lf_cols)))

# ---- STEP 0: a-path gate -----------------------------------------------
# LF ~ PRS + basec (linear, NO PTB in model). One row per (PRS, LF) pair.

run_apath_one <- function(df, prs, lf, basec) {
  form <- as.formula(paste(lf, "~", paste(c(prs, basec), collapse = " + ")))
  fit  <- lm(form, data = df)
  co   <- summary(fit)$coefficients
  ci   <- confint(fit, parm = prs, level = 0.95)
  data.frame(
    PRS = prs, LF = lf,
    alpha1 = co[prs, "Estimate"],
    se     = co[prs, "Std. Error"],
    ci_lo  = ci[1, 1],
    ci_hi  = ci[1, 2],
    p_value = co[prs, "Pr(>|t|)"],
    n = nrow(df),
    stringsAsFactors = FALSE
  )
}

run_apath_grid <- function(df, prs_cols, lf_cols, basec) {
  grid <- expand.grid(PRS = prs_cols, LF = lf_cols, stringsAsFactors = FALSE)
  rows <- lapply(seq_len(nrow(grid)), function(i) {
    run_apath_one(df, grid$PRS[i], grid$LF[i], basec)
  })
  out <- do.call(rbind, rows)
  out$p_fdr <- p.adjust(out$p_value, method = "BH")
  out$pass_apath_gate <- out$p_fdr < ALPHA_FDR
  out
}

cat(sprintf("[%s] Step 0: a-path gate over %d x %d = %d pairs (main grid)\n",
            Sys.time(), length(prs_cols), length(lf_cols),
            length(prs_cols) * length(lf_cols)))
apath_main <- run_apath_grid(df, prs_cols, lf_cols, BASEC)
write.csv(apath_main, file.path(OUTPUT_DIR, "apath_results.csv"), row.names = FALSE)

n_gated_main <- sum(apath_main$pass_apath_gate)
cat(sprintf("[%s] a-path gate: %d / %d pairs pass BH-FDR < %.2f\n",
            Sys.time(), n_gated_main, nrow(apath_main), ALPHA_FDR))

# ---- STEPS 1-2: cmest decomposition for gated-in pairs -----------------

# note: Only pairs whose a-path (LF ~ PRS + basec) survives BH-FDR < 0.05 get passed into run_cmest_grid at all 

run_cmest_one <- function(df, prs, lf, basec, nboot) {
  res <- tryCatch({
    invisible(capture.output({
      fit <- cmest(
        data = df, model = "rb", outcome = "PTB", # rb = regression-based approach by Valeri et al. (2013) and VanderWeele et al. (2014). 
        exposure = prs, mediator = lf, 
        EMint = TRUE, # TRUE when there is exposure-mediator interaction in yreg
        basec = basec,
        yreg = "logistic",  # outcome regression model (outcome ~ exposure + mediator + covariates)
        mreg = list("linear"), # a list specifying a regression model for each variable in mediator (moderator ~ expsoure and covariates)
        astar = 0, # the control value for the exposure. Default is 0.
        a = 1, # the active value for the exposure. Default is 1.
        mval = list(0), #  list specifying a value for each variable in mediator at which the variable is controlled
        estimation = "imputation",  # direct counterfactual imputation estimation. point estimate of each causal effect is obtained by imputing counterfactuals directly.
                                    # "imputation" vs "paramfucn" (closed form exact solution); 
                                    # to use paramfunc -> outcome should be rare (<10%) if yreg  "logistic" or "coxph"
        inference = "bootstrap", nboot = nboot
      )
    }))
    pe  <- fit$effect.pe
    lo  <- fit$effect.ci.low
    hi  <- fit$effect.ci.high
    pv  <- fit$effect.pval
    data.frame(
      PRS = prs, LF = lf,
      NDE = pe["Rpnde"], NDE_ci_lo = lo["Rpnde"], NDE_ci_hi = hi["Rpnde"], NDE_p = pv["Rpnde"],
      NIE = pe["Rtnie"], NIE_ci_lo = lo["Rtnie"], NIE_ci_hi = hi["Rtnie"], NIE_p = pv["Rtnie"],
      TE  = pe["Rte"],   TE_ci_lo  = lo["Rte"],   TE_ci_hi  = hi["Rte"],   TE_p  = pv["Rte"],
      prop_mediated = pe["pm"], prop_mediated_ci_lo = lo["pm"], prop_mediated_ci_hi = hi["pm"],
      prop_mediated_p = pv["pm"],
      nboot = nboot, error = NA_character_,
      stringsAsFactors = FALSE
    )
  }, error = function(e) {
    data.frame(
      PRS = prs, LF = lf,
      NDE = NA, NDE_ci_lo = NA, NDE_ci_hi = NA, NDE_p = NA,
      NIE = NA, NIE_ci_lo = NA, NIE_ci_hi = NA, NIE_p = NA,
      TE = NA, TE_ci_lo = NA, TE_ci_hi = NA, TE_p = NA,
      prop_mediated = NA, prop_mediated_ci_lo = NA, prop_mediated_ci_hi = NA,
      prop_mediated_p = NA,
      nboot = nboot, error = conditionMessage(e),
      stringsAsFactors = FALSE
    )
  })
  rownames(res) <- NULL
  res
}

run_cmest_grid <- function(df, pairs_df, basec, nboot, n_cores) {
  if (nrow(pairs_df) == 0) return(NULL)
  jobs <- mclapply(seq_len(nrow(pairs_df)), function(i) {
    run_cmest_one(df, pairs_df$PRS[i], pairs_df$LF[i], basec, nboot)
  }, mc.cores = n_cores)
  do.call(rbind, jobs)
}

gated_main <- apath_main[apath_main$pass_apath_gate, c("PRS", "LF")]
cat(sprintf("[%s] Steps 1-2: running cmest on %d gated-in pairs (main grid)\n",
            Sys.time(), nrow(gated_main)))
mediation_main <- run_cmest_grid(df, gated_main, BASEC, NBOOT, N_CORES)


# NOTE: 
# Mediation_main holds one row per (PRS, LF) pair that passed the "a-path gate" (Step 0) 
#   and was run through cmest() — CMAverse's causal mediation estimator (Steps 1-2).             
# Each row has a Natural Indirect Effect (NIE) with a p-value (NIE_p) testing 
#   whether PRS's effect on PTB is significantly mediated through that latent factor.
if (!is.null(mediation_main) && nrow(mediation_main) > 0) {
  ok <- !is.na(mediation_main$NIE_p)
  mediation_main$NIE_p_fdr <- NA_real_
  mediation_main$NIE_p_fdr[ok] <- p.adjust(mediation_main$NIE_p[ok], method = "BH")
  mediation_main$pass_nie_fdr <- !is.na(mediation_main$NIE_p_fdr) & mediation_main$NIE_p_fdr < ALPHA_FDR
} else {
  mediation_main <- data.frame(
    PRS = character(), LF = character(), NDE = numeric(), NDE_ci_lo = numeric(),
    NDE_ci_hi = numeric(), NDE_p = numeric(), NIE = numeric(), NIE_ci_lo = numeric(),
    NIE_ci_hi = numeric(), NIE_p = numeric(), TE = numeric(), TE_ci_lo = numeric(),
    TE_ci_hi = numeric(), TE_p = numeric(), prop_mediated = numeric(),
    prop_mediated_ci_lo = numeric(), prop_mediated_ci_hi = numeric(),
    prop_mediated_p = numeric(), nboot = integer(), error = character(),
    NIE_p_fdr = numeric(), pass_nie_fdr = logical()
  )
}
write.csv(mediation_main, file.path(OUTPUT_DIR, "mediation_results.csv"), row.names = FALSE)

n_nie_survivors <- sum(mediation_main$pass_nie_fdr, na.rm = TRUE)
cat(sprintf("[%s] cmest done: %d fit, %d NIE survive BH-FDR < %.2f\n",
            Sys.time(), sum(is.na(mediation_main$error)), n_nie_survivors, ALPHA_FDR))

# ---- STEP 3: E-value on the NIE ----------------------------------------
# Empirical PTB prevalence in this sample is ~39% (incidental sample
# composition, confirmed not a deliberate case-control design) -- outcome is
# not rare, so evalues.OR(..., rare = FALSE) is used rather than treating OR
# as RR directly.

extract_evalue <- function(est, lo, hi) {
  if (is.na(est) || is.na(lo) || is.na(hi)) {
    return(c(evalue_point = NA_real_, evalue_ci = NA_real_))
  }
  ev <- tryCatch(
    suppressMessages(evalues.OR(est = est, lo = lo, hi = hi, rare = FALSE)),
    error = function(e) NULL
  )
  if (is.null(ev)) return(c(evalue_point = NA_real_, evalue_ci = NA_real_))
  ev_point <- ev["E-values", "point"]
  ci_candidates <- ev["E-values", c("lower", "upper")]
  ci_candidates <- ci_candidates[!is.na(ci_candidates)]
  ev_ci <- if (length(ci_candidates) > 0) ci_candidates[1] else NA_real_
  c(evalue_point = unname(ev_point), evalue_ci = unname(ev_ci))
}

build_evalue_table <- function(mediation_df) {
  if (nrow(mediation_df) == 0) {
    return(data.frame(PRS = character(), LF = character(), NIE = numeric(),
                       NIE_ci_lo = numeric(), NIE_ci_hi = numeric(),
                       evalue_point = numeric(), evalue_ci = numeric()))
  }
  fitted <- mediation_df[is.na(mediation_df$error), ]
  if (nrow(fitted) == 0) {
    return(data.frame(PRS = character(), LF = character(), NIE = numeric(),
                       NIE_ci_lo = numeric(), NIE_ci_hi = numeric(),
                       evalue_point = numeric(), evalue_ci = numeric()))
  }
  ev_rows <- lapply(seq_len(nrow(fitted)), function(i) {
    ev <- extract_evalue(fitted$NIE[i], fitted$NIE_ci_lo[i], fitted$NIE_ci_hi[i])
    data.frame(PRS = fitted$PRS[i], LF = fitted$LF[i],
               NIE = fitted$NIE[i], NIE_ci_lo = fitted$NIE_ci_lo[i],
               NIE_ci_hi = fitted$NIE_ci_hi[i],
               evalue_point = ev["evalue_point"], evalue_ci = ev["evalue_ci"],
               stringsAsFactors = FALSE)
  })
  do.call(rbind, ev_rows)
}

evalue_main <- build_evalue_table(mediation_main)
write.csv(evalue_main, file.path(OUTPUT_DIR, "evalue_results.csv"), row.names = FALSE)
cat(sprintf("[%s] E-values computed for %d pairs\n", Sys.time(), nrow(evalue_main)))

# ---- STEP 4: negative control (permuted LF) ----------------------------
# LF_negctrl_permuted was built in Python by shuffling one real LF's values
# across individuals (fixed seed), destroying any true PRS/LF or LF/PTB
# relationship while preserving its marginal distribution. Full Steps 0-3
# rerun here, reported separately from the main grid (own FDR family).

cat(sprintf("[%s] Step 4: negative control (permuted LF) over %d PRS\n",
            Sys.time(), length(prs_cols)))
apath_negctrl <- run_apath_grid(df, prs_cols, negctrl_col, BASEC)
n_gated_negctrl <- sum(apath_negctrl$pass_apath_gate)
cat(sprintf("[%s] negative control a-path gate: %d / %d pass BH-FDR < %.2f\n",
            Sys.time(), n_gated_negctrl, nrow(apath_negctrl), ALPHA_FDR))

gated_negctrl <- apath_negctrl[apath_negctrl$pass_apath_gate, c("PRS", "LF")]
mediation_negctrl <- run_cmest_grid(df, gated_negctrl, BASEC, NBOOT, N_CORES)
if (!is.null(mediation_negctrl) && nrow(mediation_negctrl) > 0) {
  ok <- !is.na(mediation_negctrl$NIE_p)
  mediation_negctrl$NIE_p_fdr <- NA_real_
  mediation_negctrl$NIE_p_fdr[ok] <- p.adjust(mediation_negctrl$NIE_p[ok], method = "BH")
  mediation_negctrl$pass_nie_fdr <- !is.na(mediation_negctrl$NIE_p_fdr) & mediation_negctrl$NIE_p_fdr < ALPHA_FDR
  evalue_negctrl <- build_evalue_table(mediation_negctrl)
} else {
  mediation_negctrl <- NULL
  evalue_negctrl <- data.frame(PRS = character(), LF = character(), NIE = numeric(),
                                NIE_ci_lo = numeric(), NIE_ci_hi = numeric(),
                                evalue_point = numeric(), evalue_ci = numeric())
}

# combine apath + mediation + evalue into one negative-control table
negctrl_out <- apath_negctrl
merge_cols <- c("NDE", "NDE_ci_lo", "NDE_ci_hi", "NDE_p", "NIE", "NIE_ci_lo",
                "NIE_ci_hi", "NIE_p", "TE", "TE_ci_lo", "TE_ci_hi", "TE_p",
                "prop_mediated", "prop_mediated_ci_lo", "prop_mediated_ci_hi",
                "prop_mediated_p", "NIE_p_fdr", "pass_nie_fdr", "error")
for (col in merge_cols) negctrl_out[[col]] <- NA
if (!is.null(mediation_negctrl) && nrow(mediation_negctrl) > 0) {
  for (i in seq_len(nrow(mediation_negctrl))) {
    idx <- which(negctrl_out$PRS == mediation_negctrl$PRS[i] & negctrl_out$LF == mediation_negctrl$LF[i])
    for (col in merge_cols) negctrl_out[idx, col] <- mediation_negctrl[i, col]
  }
}
negctrl_out$evalue_point <- NA
negctrl_out$evalue_ci <- NA
if (nrow(evalue_negctrl) > 0) {
  for (i in seq_len(nrow(evalue_negctrl))) {
    idx <- which(negctrl_out$PRS == evalue_negctrl$PRS[i] & negctrl_out$LF == evalue_negctrl$LF[i])
    negctrl_out$evalue_point[idx] <- evalue_negctrl$evalue_point[i]
    negctrl_out$evalue_ci[idx] <- evalue_negctrl$evalue_ci[i]
  }
}
write.csv(negctrl_out, file.path(OUTPUT_DIR, "negative_control_results.csv"), row.names = FALSE)

n_negctrl_survivors <- sum(negctrl_out$pass_nie_fdr, na.rm = TRUE)
negctrl_flag <- n_negctrl_survivors > 0
cat(sprintf("[%s] negative control: %d NIE survive BH-FDR (should be 0). Flag: %s\n",
            Sys.time(), n_negctrl_survivors, negctrl_flag))

# ---- README -------------------------------------------------------------

evalue_range_txt <- if (nrow(evalue_main) > 0 && any(!is.na(evalue_main$evalue_point))) {
  sprintf("%.2f - %.2f", min(evalue_main$evalue_point, na.rm = TRUE),
          max(evalue_main$evalue_point, na.rm = TRUE))
} else "n/a (no pairs reached Step 3)"

readme <- c(
  "# PRS -> LF -> PTB mediation analysis",
  "",
  sprintf("Generated: %s", Sys.time()),
  "",
  "## Causal model",
  "PRS (X, germline, fixed at conception) -> LF (M, antepartum-only EHR latent",
  "factor) -> PTB (Y, binary, collider), plus a direct PRS -> PTB arrow. PTB is",
  "never conditioned on / stratified on anywhere in this pipeline -- it appears",
  "only as the outcome-regression LHS.",
  "",
  "## Data",
  sprintf("- LF rank: %d", RANK),
  sprintf("- N = %d, PTB prevalence = %.1f%%", n_final, 100 * ptb_prevalence),
  paste0("- PTB prevalence note: this genotyped + antepartum-LF + white-cohort ",
         "subsample is enriched to ~39% PTB vs a ~10% real-world rate. Confirmed ",
         "with the analyst this reflects incidental sample composition (who has ",
         "both genotyping and antepartum EHR data), not a deliberate case-control ",
         "design. No case-control correction was applied in cmest; Step 3 uses ",
         "evalues.OR(rare = FALSE) with this empirical prevalence."),
  sprintf("- PRS: %d scores (standardized, mean 0 SD 1)", length(prs_cols)),
  sprintf("- LF: %d antepartum-only latent factors (standardized, mean 0 SD 1), ",
          length(lf_cols)),
  "  all from one PARAFAC decomposition of the 'predelivery' tensor -- ",
  "  antepartum-only by construction at the decomposition level (see ",
  "  data_prep_provenance.json in this directory for the path-based verification).",
  paste0("- basec (measured confounders C): ", paste(BASEC, collapse = ", "),
         ". No SES/insurance/comorbidity-index data exists for this cohort; ",
         "these are unmeasured confounders whose plausible impact on the NIE ",
         "is probed by the Step 3 E-value, not adjusted for directly."),
  "",
  "## Pipeline results",
  sprintf("- Step 0 (a-path gate): %d / %d PRS x LF pairs pass BH-FDR < %.2f",
          n_gated_main, nrow(apath_main), ALPHA_FDR),
  sprintf("- Steps 1-2 (cmest): %d pairs decomposed (NDE/NIE/TE/proportion mediated, bootstrap n=%d)",
          nrow(mediation_main), NBOOT),
  sprintf("- NIE survivors after separate BH-FDR < %.2f: %d", ALPHA_FDR, n_nie_survivors),
  sprintf("- Step 3 (E-value) range across decomposed pairs: %s", evalue_range_txt),
  "",
  "## Negative control (Step 4)",
  paste0("Permuted one real LF's values across individuals (fixed seed), destroying ",
         "any true PRS/LF or LF/PTB relationship while preserving its marginal ",
         "distribution. Full Steps 0-3 rerun on this column vs all PRS, own FDR family."),
  sprintf("- a-path gate: %d / %d PRS pass BH-FDR < %.2f",
          n_gated_negctrl, nrow(apath_negctrl), ALPHA_FDR),
  sprintf("- NIE survivors after BH-FDR: %d (expected: 0)", n_negctrl_survivors),
  if (negctrl_flag) {
    "- **FLAG: negative control shows apparent mediation. Treat main-grid NIE survivors with caution -- the pipeline may be manufacturing signal.**"
  } else {
    "- Negative control shows no mediation, as expected. No evidence the pipeline manufactures signal."
  },
  "",
  "## Files",
  "- apath_results.csv: Step 0 a-path (LF ~ PRS + basec) for every PRS x LF pair, raw + BH-FDR p-values, gate pass/fail.",
  "- mediation_results.csv: cmest NDE/NIE/TE/proportion mediated (+ 95% CI, p-value) for a-path-gated pairs; NIE_p_fdr and pass_nie_fdr from the separate NIE FDR family.",
  "- evalue_results.csv: E-value (point + CI limit nearest null) on the NIE for every decomposed pair.",
  "- negative_control_results.csv: Steps 0-3 combined, for the permuted LF vs all PRS.",
  ""
)
writeLines(readme, file.path(OUTPUT_DIR, "README.md"))

cat(sprintf("[%s] Done. Outputs written to %s\n", Sys.time(), OUTPUT_DIR))
