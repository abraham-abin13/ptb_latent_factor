# =====================================================================
# Per-factor GxE set-interaction analysis (iSKAT)
# Test whether 76 maternal PRS modify the association between each
# PARAFAC latent factor and preterm birth. One set-level test per factor.
# Author: Abin
# =====================================================================

rm(list = ls())

current_date <- format(Sys.Date(), "%Y_%m_%d")
cat("Script run on:", current_date, "\n")

# ---- Paths ----
base_dir       <- "/home/abrahama6/Documents/research/latent_topics_ptb/revisions/prs_lf_ptb"
input_dir      <- file.path(base_dir, "results", "regression_inputs")
df_path        <- file.path(input_dir, "prs_covar_lf_df.csv")
prs_names_path <- file.path(input_dir, "prs_col_names.txt")
lf_names_path  <- file.path(input_dir, "lf_cols.txt")
pca_names_path <- file.path(input_dir, "pca_col_names.txt")
out_dir        <- file.path(base_dir, "results", "iskat")

# ---- Toggles ----
lf_transform       <- "rank_normal"   # or "zscore"
select_by_variance  <- TRUE
var_percentile      <- 0.80
use_skato           <- TRUE
equal_prs_weights   <- TRUE
drilldown_method    <- "lasso_stability"  # or "per_prs_lrt"

# ---- Thresholds / misc ----
fdr_threshold <- 0.05
seed          <- 1234
dry_run       <- FALSE
dry_run_n     <- 2

set.seed(seed)

# ---- Install / load packages ----
required_pkgs <- c("data.table", "RNOmni", "glmnet")
for (pkg in required_pkgs) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    cat("Installing", pkg, "from CRAN...\n")
    install.packages(pkg, repos = "https://cran.r-project.org")
  }
}

if (!requireNamespace("iSKAT", quietly = TRUE)) {
  cat("Installing iSKAT from GitHub (lin-lab/iSKAT-GESAT)...\n")
  if (!requireNamespace("remotes", quietly = TRUE))
    install.packages("remotes", repos = "https://cran.r-project.org")
  remotes::install_github("lin-lab/iSKAT-GESAT")
}

library(data.table)
library(RNOmni)
library(iSKAT)
library(glmnet)

# Patch iSKAT for R >= 4.0 where class(matrix) returns c("matrix","array")
# causing `if (class(X) != "matrix")` to error with "condition has length > 1"
patch_iskat <- function() {
  src <- deparse(body(iSKAT::iSKAT))
  src <- gsub('class\\(X\\) != "matrix"', "!is.matrix(X)", src)
  src <- gsub('class\\(Z\\) != "matrix"', "!is.matrix(Z)", src)
  src <- gsub('class\\(E\\) != "matrix"', "!is.matrix(E)", src)
  src <- gsub('class\\(Y\\) != "matrix"', "!is.matrix(Y)", src)
  new_body <- parse(text = paste(src, collapse = "\n"))
  new_fn <- iSKAT::iSKAT
  body(new_fn) <- new_body[[1]]
  environment(new_fn) <- asNamespace("iSKAT")
  assignInNamespace("iSKAT", new_fn, ns = "iSKAT")
}
patch_iskat()
cat("iSKAT patched for R", R.version.string, "\n")

cat("\n===== Session Info =====\n")
print(sessionInfo())

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# =====================================================================
# Step 0 — Load and resolve inputs
# =====================================================================
cat("\n===== Step 0: Load and resolve inputs =====\n")

df <- fread(df_path, data.table = FALSE)
cat("Loaded CSV:", nrow(df), "rows x", ncol(df), "columns\n")

read_name_file <- function(path, label) {
  raw <- readLines(path)
  nms <- trimws(raw)
  nms <- nms[nms != ""]
  cat(sprintf("\n%s: %d names loaded from %s\n", label, length(nms), basename(path)))
  cat("  First few:", head(nms, 5), "\n")
  cat("  Last few: ", tail(nms, 3), "\n")
  nms
}

prs_cols <- read_name_file(prs_names_path, "PRS")
lf_cols  <- read_name_file(lf_names_path,  "LF")
pca_cols <- read_name_file(pca_names_path, "PCA")

cat(sprintf("\nExpected counts — PRS: 76, LF: 33, PCA: variable\n"))
cat(sprintf("Actual   counts — PRS: %d, LF: %d, PCA: %d\n",
            length(prs_cols), length(lf_cols), length(pca_cols)))

# --- Identify outcome column ---
outcome_candidates <- grep("ptb|preterm|preg_type|outcome|case",
                           names(df), ignore.case = TRUE, value = TRUE)
cat("\nOutcome column candidates:", paste(outcome_candidates, collapse = ", "), "\n")

outcome_col <- "preg_type"
cat("Using outcome column:", outcome_col, "\n")
cat("Unique values:", paste(sort(unique(df[[outcome_col]])), collapse = ", "), "\n")

# Convert outcome to binary 0/1
if (is.character(df[[outcome_col]]) || is.factor(df[[outcome_col]])) {
  vals <- tolower(as.character(df[[outcome_col]]))
  preterm_labels <- c("preterm", "ptb", "1", "yes", "true", "case")
  nonpreterm_labels <- c("not-preterm", "not_preterm", "term", "control",
                         "0", "no", "false")

  if (all(vals %in% c(preterm_labels, nonpreterm_labels))) {
    df$Y_binary <- as.integer(vals %in% preterm_labels)
  } else {
    stop("Cannot map outcome values to binary. Unique values: ",
         paste(unique(df[[outcome_col]]), collapse = ", "))
  }
  outcome_col_binary <- "Y_binary"
  cat("Converted to binary — PTB=1:", sum(df$Y_binary),
      " non-PTB=0:", sum(df$Y_binary == 0), "\n")
} else {
  outcome_col_binary <- outcome_col
  stopifnot(all(df[[outcome_col]] %in% c(0, 1)))
  cat("Already binary — 1:", sum(df[[outcome_col]]),
      " 0:", sum(df[[outcome_col]] == 0), "\n")
}

# # --- Validate column names ---
# prs_missing <- setdiff(prs_cols, names(df))
# lf_missing  <- setdiff(lf_cols, names(df))
# pca_missing <- setdiff(pca_cols, names(df))

# if (length(prs_missing) > 0)
#   stop("PRS columns missing from df: ", paste(prs_missing, collapse = ", "))
# if (length(lf_missing) > 0)
#   stop("LF columns missing from df: ", paste(lf_missing, collapse = ", "))
# if (length(pca_missing) > 0)
#   stop("PCA columns missing from df: ", paste(pca_missing, collapse = ", "))

# cat("\nAll name-file columns found in dataframe. ✓\n")

# # --- Surface unassigned columns ---
# all_assigned <- c(prs_cols, lf_cols, pca_cols, outcome_col)
# leftover <- setdiff(names(df), c(all_assigned, outcome_col_binary))
# if (length(leftover) > 0) {
#   cat("\nUnassigned df columns (possible covariates or IDs):\n")
#   for (col in leftover) {
#     cat(sprintf("  %-30s  class: %-10s  unique: %d\n",
#                 col, class(df[[col]])[1], length(unique(df[[col]]))))
#   }
# } else {
#   cat("\nNo unassigned columns.\n")
# }

# --- Build design pieces ---
G <- as.matrix(df[, prs_cols])
W <- as.matrix(df[, lf_cols])
C <- as.matrix(df[, pca_cols])
Y <- as.matrix(df[[outcome_col_binary]])

cat(sprintf("\nDesign pieces built:\n"))
cat(sprintf("  G (PRS):    %d × %d\n", nrow(G), ncol(G)))
cat(sprintf("  W (LF):     %d × %d\n", nrow(W), ncol(W)))
cat(sprintf("  C (PCA):    %d × %d\n", nrow(C), ncol(C)))
cat(sprintf("  Y (outcome):%d × %d\n", nrow(Y), ncol(Y)))

# =====================================================================
# Step 1 — QC
# =====================================================================
cat("\n===== Step 1: QC =====\n")

cat("Row count:", nrow(df), "\n")

report_missingness <- function(mat, label) {
  n_miss <- sum(is.na(mat))
  pct <- 100 * n_miss / length(mat)
  cat(sprintf("  %s: %d missing values (%.2f%%)\n", label, n_miss, pct))
  if (n_miss > 0) {
    col_miss <- colSums(is.na(mat))
    worst <- head(sort(col_miss[col_miss > 0], decreasing = TRUE), 5)
    cat("    Worst columns:", paste(names(worst), worst, sep = "=", collapse = ", "), "\n")
  }
}

report_missingness(G, "G (PRS)")
report_missingness(W, "W (LF)")
report_missingness(C, "C (PCA)")
cat(sprintf("  Y (outcome): %d missing values\n", sum(is.na(Y))))

dup_rows <- sum(duplicated(df[, c(prs_cols, lf_cols, pca_cols)]))
cat("Duplicate rows (across G/W/C):", dup_rows, "\n")

# Complete-case analysis — keep N identical across all factor tests
complete_mask <- complete.cases(G, W, C, Y)
n_dropped <- sum(!complete_mask)
cat(sprintf("Complete cases: %d / %d (dropped %d)\n",
            sum(complete_mask), length(complete_mask), n_dropped))

G <- G[complete_mask, , drop = FALSE]
W <- W[complete_mask, , drop = FALSE]
C <- C[complete_mask, , drop = FALSE]
Y <- Y[complete_mask, , drop = FALSE]

N <- nrow(G)
cat("Final N for all tests:", N, "\n")

# =====================================================================
# Step 3 — Select factors by variance (on RAW values, BEFORE transform)
# =====================================================================
cat("\n===== Step 3: Variance-based factor selection (on raw values) =====\n")

factor_vars <- apply(W, 2, var, na.rm = TRUE)
var_threshold <- quantile(factor_vars, probs = var_percentile)
cat(sprintf("Variance percentile threshold (%.0f%%): %.6e\n",
            var_percentile * 100, var_threshold))

var_table <- data.frame(
  factor      = lf_cols,
  variance    = factor_vars,
  pctl_rank   = rank(factor_vars) / length(factor_vars),
  stringsAsFactors = FALSE
)
var_table$kept <- var_table$variance > var_threshold
var_table <- var_table[order(-var_table$variance), ]

cat("\nFactor variance table:\n")
print(var_table, row.names = FALSE)

if (select_by_variance) {
  kept_factors <- var_table$factor[var_table$kept]
} else {
  kept_factors <- lf_cols
  cat("select_by_variance = FALSE → keeping all", length(lf_cols), "factors\n")
}

cat(sprintf("\nRetained %d / %d factors: %s\n",
            length(kept_factors), length(lf_cols),
            paste(kept_factors, collapse = ", ")))

W_keep_raw <- W[, kept_factors, drop = FALSE]

# =====================================================================
# Step 2 — Standardize
# =====================================================================
cat("\n===== Step 2: Standardize =====\n")

# Z-score G
G_z <- scale(G)
zero_var_g <- which(attr(G_z, "scaled:scale") == 0)
if (length(zero_var_g) > 0) {
  cat("WARNING: Zero-variance PRS columns (set to 0):",
      prs_cols[zero_var_g], "\n")
  G_z[, zero_var_g] <- 0
}
# Replace any NaN from 0/0 division
G_z[is.nan(G_z)] <- 0
cat("G standardized (z-scored):", ncol(G_z), "columns\n")

# Transform W_keep
if (lf_transform == "rank_normal") {
  cat("Applying RankNorm (inverse-normal) transform to retained factors\n")
  W_keep <- apply(W_keep_raw, 2, RNOmni::RankNorm)
} else if (lf_transform == "zscore") {
  cat("Applying z-score transform to retained factors\n")
  W_keep <- scale(W_keep_raw)
} else {
  stop("Unknown lf_transform: ", lf_transform)
}
W_keep <- as.matrix(W_keep)
cat("W_keep transformed:", ncol(W_keep), "columns\n")

# C left as-is
cat("C (covariates) left as-is:", ncol(C), "columns\n")

# =====================================================================
# Step 4 — Per-factor iSKAT
# =====================================================================
cat("\n===== Step 4: Per-factor iSKAT =====\n")

# Verify iSKAT function signature
cat("\niSKAT function signature:\n")
print(args(iSKAT::iSKAT))
cat("\nNote: iSKAT adjusts for G (Z) and E main effects internally.\n")
cat("X contains ONLY covariates (PCs). PRS main effects are NOT in X.\n")

# p/n ratio check (iSKAT recommendation: p/n < 1/3)
p_n_ratio <- ncol(G_z) / N
cat(sprintf("p/n ratio: %d/%d = %.3f (recommended < 0.333)\n",
            ncol(G_z), N, p_n_ratio))
if (p_n_ratio >= 1/3) {
  cat("WARNING: p/n >= 1/3 — iSKAT large-sample asymptotics may not hold.\n")
}

# Set up weights
n_prs <- ncol(G_z)
if (equal_prs_weights) {
  w_z <- rep(1, n_prs)
  w_v <- rep(1, n_prs)
  cat("Using equal/uniform weights for all", n_prs, "PRS\n")
} else {
  w_z <- NULL
  w_v <- NULL
  cat("Using default iSKAT weighting (beta density)\n")
}

# SKAT-O rho grid
if (use_skato) {
  r_corr <- (0:10) / 10
  cat("Using SKAT-O (optimal rho search): r.corr =", paste(r_corr, collapse = ","), "\n")
} else {
  r_corr <- 0
  cat("Using SKAT (r.corr = 0)\n")
}

# Determine which factors to test
if (dry_run) {
  factors_to_test <- head(kept_factors, dry_run_n)
  cat(sprintf("\n*** DRY RUN: testing %d of %d retained factors ***\n",
              length(factors_to_test), length(kept_factors)))
} else {
  factors_to_test <- kept_factors
}

cat(sprintf("Testing %d factors: %s\n",
            length(factors_to_test), paste(factors_to_test, collapse = ", ")))

# Run iSKAT per factor
results_list <- list()

for (j in seq_along(factors_to_test)) {
  fct <- factors_to_test[j]
  cat(sprintf("\n--- Factor %d/%d: %s ---\n", j, length(factors_to_test), fct))

  E_j <- W_keep[, fct, drop = FALSE]

  res <- tryCatch({
    out <- iSKAT::iSKAT(
      Z          = G_z,
      Y          = Y,
      E          = E_j,
      X          = C,
      out_type   = "D",
      weights.Z  = w_z,
      weights.V  = w_v,
      r.corr     = r_corr,
      scale.Z    = FALSE,
      is_check_genotype = FALSE
    )
    cat(sprintf("  p-value: %.4e\n", out$pvalue))
    data.frame(
      factor   = fct,
      p_value  = out$pvalue,
      status   = "OK",
      message  = "",
      stringsAsFactors = FALSE
    )
  }, warning = function(w) {
    cat("  WARNING:", conditionMessage(w), "\n")
    out <- suppressWarnings(iSKAT::iSKAT(
      Z          = G_z,
      Y          = Y,
      E          = E_j,
      X          = C,
      out_type   = "D",
      weights.Z  = w_z,
      weights.V  = w_v,
      r.corr     = r_corr,
      scale.Z    = FALSE,
      is_check_genotype = FALSE
    ))
    cat(sprintf("  p-value (with warning): %.4e\n", out$pvalue))
    data.frame(
      factor   = fct,
      p_value  = out$pvalue,
      status   = "WARNING",
      message  = conditionMessage(w),
      stringsAsFactors = FALSE
    )
  }, error = function(e) {
    cat("  ERROR:", conditionMessage(e), "\n")
    data.frame(
      factor   = fct,
      p_value  = NA_real_,
      status   = "ERROR",
      message  = conditionMessage(e),
      stringsAsFactors = FALSE
    )
  })

  results_list[[j]] <- res
}

results_df <- do.call(rbind, results_list)

cat("\n===== Per-factor iSKAT results =====\n")
print(results_df, row.names = FALSE)

# =====================================================================
# Step 5 — Multiple-testing correction
# =====================================================================
cat("\n===== Step 5: BH-FDR correction =====\n")

valid_mask <- !is.na(results_df$p_value)
n_valid <- sum(valid_mask)
n_failed <- sum(!valid_mask)

if (n_failed > 0) {
  cat("Dropping", n_failed, "failed factor(s) before BH correction:",
      results_df$factor[!valid_mask], "\n")
}

results_df$p_bh <- NA_real_
if (n_valid > 0) {
  results_df$p_bh[valid_mask] <- p.adjust(results_df$p_value[valid_mask],
                                           method = "BH")
}
results_df$fdr_sig <- results_df$p_bh < fdr_threshold

cat("\nResults with BH-adjusted p-values:\n")
print(results_df[, c("factor", "p_value", "p_bh", "fdr_sig", "status")],
      row.names = FALSE)

n_hits <- sum(results_df$fdr_sig, na.rm = TRUE)
cat(sprintf("\nFactors passing FDR < %.2f: %d\n", fdr_threshold, n_hits))

# =====================================================================
# Step 6 — Gated drill-down (only if >= 1 factor passes FDR)
# =====================================================================
if (n_hits > 0 && !dry_run) {
  cat("\n===== Step 6: Drill-down for significant factors =====\n")

  hit_factors <- results_df$factor[results_df$fdr_sig & !is.na(results_df$fdr_sig)]

  for (fct in hit_factors) {
    cat(sprintf("\n--- Drill-down: %s (method: %s) ---\n", fct, drilldown_method))
    E_j <- W_keep[, fct]

    if (drilldown_method == "per_prs_lrt") {
      # (a) Per-PRS logistic interaction LRT
      lrt_results <- data.frame(
        prs = prs_cols,
        p_lrt = NA_real_,
        beta_interaction = NA_real_,
        stringsAsFactors = FALSE
      )

      for (k in seq_along(prs_cols)) {
        prs_k <- G_z[, k]
        dat_k <- data.frame(
          y = as.numeric(Y),
          prs = prs_k,
          lf = E_j,
          C
        )
        cov_formula <- paste("y ~ prs + lf + prs:lf +",
                             paste(pca_cols, collapse = " + "))
        red_formula <- paste("y ~ prs + lf +",
                             paste(pca_cols, collapse = " + "))

        fit_full <- tryCatch(
          glm(as.formula(cov_formula), data = dat_k, family = binomial),
          warning = function(w) {
            cat("    Convergence warning for", prs_cols[k], ":", conditionMessage(w), "\n")
            suppressWarnings(glm(as.formula(cov_formula), data = dat_k, family = binomial))
          },
          error = function(e) NULL
        )
        fit_red <- tryCatch(
          glm(as.formula(red_formula), data = dat_k, family = binomial),
          warning = function(w) {
            suppressWarnings(glm(as.formula(red_formula), data = dat_k, family = binomial))
          },
          error = function(e) NULL
        )

        if (!is.null(fit_full) && !is.null(fit_red)) {
          lr_test <- anova(fit_red, fit_full, test = "Chisq")
          lrt_results$p_lrt[k] <- lr_test[2, "Pr(>Chi)"]
          int_coef <- grep("prs:lf", names(coef(fit_full)), value = TRUE)
          if (length(int_coef) > 0)
            lrt_results$beta_interaction[k] <- coef(fit_full)[int_coef]
        }
      }

      lrt_results$p_bh <- p.adjust(lrt_results$p_lrt, method = "BH")
      lrt_results$sig <- lrt_results$p_bh < fdr_threshold
      lrt_results <- lrt_results[order(lrt_results$p_lrt), ]

      cat("  Top 10 PRS by interaction LRT:\n")
      print(head(lrt_results, 10), row.names = FALSE)

      n_prs_sig <- sum(lrt_results$sig, na.rm = TRUE)
      if (n_prs_sig == 0) {
        cat("  NOTE: Significant set-level signal but no individual PRS survives",
            "FDR — this is a legitimate diffuse-signal result.\n")
      } else {
        cat(sprintf("  %d PRS pass FDR:\n", n_prs_sig))
        print(lrt_results[lrt_results$sig & !is.na(lrt_results$sig), ],
              row.names = FALSE)
      }

      fwrite(lrt_results,
             file.path(out_dir, paste0("drilldown_lrt_", fct, ".csv")))

    } else if (drilldown_method == "lasso_stability") {
      # (b) Elastic-net + stability selection
      n_resamples <- 100
      select_freq <- matrix(0, nrow = n_prs, ncol = 1,
                            dimnames = list(prs_cols, "freq"))

      interaction_mat <- G_z * E_j

      X_enet <- cbind(C, G_z, E_j, interaction_mat)
      colnames(X_enet) <- c(
        pca_cols,
        paste0("main_", prs_cols),
        "lf_main",
        paste0("int_", prs_cols)
      )

      # Penalty factor: penalize only interaction terms
      pen_factor <- rep(0, ncol(X_enet))
      int_idx <- grep("^int_", colnames(X_enet))
      pen_factor[int_idx] <- 1

      cat("  Running stability selection (", n_resamples, " resamples)...\n")
      for (b in seq_len(n_resamples)) {
        set.seed(seed + b)
        sub_idx <- sample(N, size = floor(N * 0.8), replace = FALSE)

        fit_en <- tryCatch(
          cv.glmnet(
            x = X_enet[sub_idx, ],
            y = as.numeric(Y[sub_idx]),
            family = "binomial",
            alpha = 0.5,
            penalty.factor = pen_factor,
            nfolds = 5
          ),
          error = function(e) NULL
        )

        if (!is.null(fit_en)) {
          coefs <- as.numeric(coef(fit_en, s = "lambda.1se"))[-1]
          selected_int <- which(coefs[int_idx] != 0)
          select_freq[selected_int, 1] <- select_freq[selected_int, 1] + 1
        }
      }

      select_freq <- select_freq / n_resamples
      stability_df <- data.frame(
        prs = prs_cols,
        selection_freq = as.numeric(select_freq),
        stringsAsFactors = FALSE
      )
      stability_df <- stability_df[order(-stability_df$selection_freq), ]

      cat("  Top 10 PRS by stability selection frequency:\n")
      print(head(stability_df, 10), row.names = FALSE)

      stable_prs <- stability_df$prs[stability_df$selection_freq > 0.6]
      if (length(stable_prs) == 0) {
        cat("  NOTE: Significant set-level signal but no individual PRS is stably",
            "selected (>60%) — this is a legitimate diffuse-signal result.\n")
      } else {
        cat(sprintf("  %d PRS stably selected (freq > 0.6):\n", length(stable_prs)))
        print(stability_df[stability_df$selection_freq > 0.6, ], row.names = FALSE)
      }

      fwrite(stability_df,
             file.path(out_dir, paste0("drilldown_stability_", fct, ".csv")))
    }
  }
} else if (n_hits == 0) {
  cat("\nNo factors passed FDR — skipping drill-down.\n")
}

# =====================================================================
# Save outputs
# =====================================================================
cat("\n===== Saving outputs =====\n")

# Column lists
writeLines(prs_cols, file.path(out_dir, "resolved_prs_cols.txt"))
writeLines(lf_cols, file.path(out_dir, "resolved_lf_cols.txt"))
writeLines(pca_cols, file.path(out_dir, "resolved_pca_cols.txt"))
writeLines(kept_factors, file.path(out_dir, "retained_factors.txt"))
cat("Column lists saved.\n")

# Variance table
fwrite(var_table, file.path(out_dir, "factor_variance_table.csv"))
cat("Factor variance table saved.\n")

# iSKAT results
fwrite(results_df, file.path(out_dir, "iskat_results.csv"))
cat("iSKAT results saved.\n")

# Run summary
summary_lines <- c(
  paste("Run date:", current_date),
  paste("Seed:", seed),
  paste("N (final):", N),
  paste("PRS count:", length(prs_cols)),
  paste("LF total:", length(lf_cols)),
  paste("LF transform:", lf_transform),
  paste("Variance selection:", select_by_variance),
  paste("Variance percentile:", var_percentile),
  paste("Variance threshold:", sprintf("%.6e", var_threshold)),
  paste("Factors tested:", length(factors_to_test)),
  paste("Factors retained:", paste(kept_factors, collapse = ", ")),
  paste("Factors tested:", paste(factors_to_test, collapse = ", ")),
  paste("SKAT-O:", use_skato),
  paste("Equal PRS weights:", equal_prs_weights),
  paste("FDR threshold:", fdr_threshold),
  paste("Factors passing FDR:", n_hits),
  paste("Dry run:", dry_run),
  "",
  "NOTE: Variance-based factor selection is a filter on factor *spread*",
  "in this cohort, not on stability or PTB-relevance. It assumes low-",
  "variance factors carry little modifiable signal and exist mainly to",
  "cut the test count. This assumption should be stated explicitly when",
  "reporting results.",
  "",
  "iSKAT main-effect adjustment: iSKAT internally adjusts for G (Z)",
  "and E main effects. PRS main effects are NOT included in the X",
  "covariate matrix to avoid double-adjustment.",
  "",
  paste("R version:", R.version.string),
  paste("iSKAT version:", packageVersion("iSKAT")),
  paste("RNOmni version:", packageVersion("RNOmni")),
  paste("data.table version:", packageVersion("data.table")),
  paste("glmnet version:", packageVersion("glmnet"))
)
writeLines(summary_lines, file.path(out_dir, "run_summary.txt"))
cat("Run summary saved.\n")

cat("\n===== DRY-RUN REPORT =====\n")
cat("1. Text-file parse confirmation:\n")
cat(sprintf("   PRS: %d names (first: %s)\n", length(prs_cols), prs_cols[1]))
cat(sprintf("   LF:  %d names (first: %s)\n", length(lf_cols), lf_cols[1]))
cat(sprintf("   PCA: %d names (first: %s)\n", length(pca_cols), pca_cols[1]))
cat("\n2. Outcome column:", outcome_col, "→ binary (Y_binary)\n")
cat("   PTB=1:", sum(df$Y_binary[complete_mask]),
    " non-PTB=0:", sum(df$Y_binary[complete_mask] == 0), "\n")
cat("\n3. Design matrices:\n")
cat(sprintf("   X (covariates) = %d columns: %s\n", ncol(C), paste(pca_cols, collapse = ", ")))
cat(sprintf("   E (per test)   = 1 column from retained LF\n"))
cat(sprintf("   Z (PRS set)    = %d columns\n", ncol(G_z)))
cat("\n4. Unassigned columns:", paste(leftover, collapse = ", "), "\n")
cat("\n5. Factor variance table (80th percentile threshold):\n")
print(var_table, row.names = FALSE)
cat(sprintf("   Threshold: %.6e — %d factors retained\n",
            var_threshold, length(kept_factors)))
cat("\n6. Null-model convergence: see per-factor status above\n")
cat("\n7. iSKAT signature:\n")
print(args(iSKAT::iSKAT))
cat("   G/E main-effect adjustment: handled internally by iSKAT\n")
cat("\n8. Per-factor p-values:\n")
print(results_df[, c("factor", "p_value", "status")], row.names = FALSE)
cat("\n*** Set dry_run <- FALSE to run all", length(kept_factors), "retained factors ***\n")

cat("\nAll outputs written to:", out_dir, "\n")
cat("Done.\n")
