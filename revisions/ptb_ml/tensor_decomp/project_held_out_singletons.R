# Project held-out individuals onto pre-learned tensor factors.
# Given a PARAFAC decomposition X ≈ A ⊗ B ⊗ C (phecode × time × individual),
# this script holds A (phecode) and B (time) constant and solves for C on a
# held-out tensor via least squares:
#   C_new = X_(3) %*% KR(B,A) %*% solve(t(KR(B,A)) %*% KR(B,A))
#
# Same as project_held_out.R, but defaults point at the singletons-only split
# (multiple gestations removed) and its own tensor decomposition.
#
# Abin Abraham
# 2026-07-05


rm(list = ls())
library(reticulate)
library(argparse)

use_python("/cm/shared/easybuild/software/Python/3.10.4-GCCcore-11.3.0/bin/python3", required = TRUE)


###
###  ARGPARSE
###
parser <- ArgumentParser()

parser$add_argument("-i", "--tensor", type="character", dest="tensor_file",
                    default="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/split_input_ml/data/singletons_split_data/held_out_tensor.pickle",
                    help="full path to held-out tensor pickle file")

parser$add_argument("-d", "--decomp_dir", type="character", dest="decomp_dir",
                    default="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/singleton_multiway_rank_33",
                    help="full path to directory containing pre-computed factor matrices")

parser$add_argument("-n", "--num_facs", type="character", dest="NUM_FACS", default="33",
                    help="number of factors")

parser$add_argument("-o", "--output_dir", type="character", dest="output_dir",
                    default="/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/decomposed_tensors/singleton_multiway_rank_33",
                    help="full path to output directory")

args <- parser$parse_args()
NUM_FACS <- as.integer(args$NUM_FACS)
OUTPUT_DIR <- args$output_dir
tensor_file <- args$tensor_file
decomp_dir <- args$decomp_dir

if (!dir.exists(OUTPUT_DIR)) {
    dir.create(OUTPUT_DIR)
} else {
    print("Dir already exists!")
}

logfile <- file.path(OUTPUT_DIR, sprintf("%s_project_held_out_log.txt", Sys.Date()))
write("Projecting held-out tensor onto pre-learned factors:", file=logfile, append=TRUE)
write(sprintf("HELD-OUT TENSOR: %s", tensor_file), file=logfile, append=TRUE)
write(sprintf("DECOMP DIR: %s", decomp_dir), file=logfile, append=TRUE)
write(sprintf("# FACTORS: %s", NUM_FACS), file=logfile, append=TRUE)


###
### Load data
###

# load held-out tensor via Python pickle
source_python("/home/abrahama6/Documents/research/latent_topics_ptb/revisions/ptb_ml/tensor_decomp/helper_funcs_for_decomp.py")
tensor <- read_pickle(tensor_file)

I_dim <- dim(tensor)[1]  # phecodes
J_dim <- dim(tensor)[2]  # time bins
K_dim <- dim(tensor)[3]  # individuals (held-out)
R <- NUM_FACS

message(sprintf("Held-out tensor dimensions: %s (phecodes), %s (time bins), %s (individuals)", I_dim, J_dim, K_dim))
write(sprintf("Held-out tensor dimensions: %s, %s, %s", I_dim, J_dim, K_dim), file=logfile, append=TRUE)

# load pre-computed factor matrices from training decomposition
phe_file <- file.path(decomp_dir, sprintf("rank_%s_phecode_factors_phe_ortho.csv", NUM_FACS))
time_file <- file.path(decomp_dir, sprintf("rank_%s_time_since_delivery_factors_phe_ortho.csv", NUM_FACS))

A <- as.matrix(read.csv(phe_file))   # I x R (phecodes x factors)
B <- as.matrix(read.csv(time_file))  # J x R (time bins x factors)

message(sprintf("Loaded A (phecode factors): %s x %s", nrow(A), ncol(A)))
message(sprintf("Loaded B (time factors): %s x %s", nrow(B), ncol(B)))

stopifnot(nrow(A) == I_dim)
stopifnot(nrow(B) == J_dim)
stopifnot(ncol(A) == R)
stopifnot(ncol(B) == R)


###
### Compute individual weights for held-out data
###

start_time <- Sys.time()

# Mode-3 unfolding of held-out tensor: K x (I*J)
X3 <- matrix(aperm(tensor, c(3, 1, 2)), nrow = K_dim)
message(sprintf("Mode-3 unfolding: %s x %s", nrow(X3), ncol(X3)))

# Khatri-Rao product of B and A: (I*J) x R
KR <- matrix(0, nrow = I_dim * J_dim, ncol = R)
for (r in 1:R) {
    KR[, r] <- kronecker(B[, r], A[, r])
}
message(sprintf("Khatri-Rao product (B, A): %s x %s", nrow(KR), ncol(KR)))

# Solve: C_new = X3 %*% KR %*% solve(t(KR) %*% KR)
# Using: t(KR) %*% KR = (t(A) %*% A) * (t(B) %*% B)  (Hadamard product)
ZtZ <- (t(A) %*% A) * (t(B) %*% B)
C_new <- X3 %*% KR %*% solve(ZtZ)

end_time <- Sys.time()
elapsed <- end_time - start_time
message(sprintf("Done. Computed held-out individual factors in %s.", format(elapsed)))
write(sprintf("Elapsed time: %s", format(elapsed)), file=logfile, append=TRUE)


###
### Write output
###
colnames(C_new) <- paste0("V", 1:R)
output_file <- file.path(OUTPUT_DIR, sprintf("rank_%s_held_out_individ_factors_phe_ortho.csv", NUM_FACS))
write.csv(C_new, output_file, row.names = FALSE)

message(sprintf("Wrote held-out individual factors (%s x %s) to: %s", nrow(C_new), ncol(C_new), output_file))
write(sprintf("OUTPUT: %s (%s x %s)", output_file, nrow(C_new), ncol(C_new)), file=logfile, append=TRUE)
