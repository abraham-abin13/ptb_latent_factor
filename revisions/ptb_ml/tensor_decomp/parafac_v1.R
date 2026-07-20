# Running tensor decomp using parafac from the multiway R package.
#
#
# Abin Abraham
# 2020-08-23



rm(list = ls())
library(multiway)
library(reticulate)
library(argparse)

use_python("/cm/shared/easybuild/software/Python/3.10.4-GCCcore-11.3.0/bin/python3", required = TRUE)
# ref:https://cran.r-project.org/web/packages/multiway/multiway.pdf
# ref: for 'const' parameters:  https://rdrr.io/cran/CMLS/src/R/const.R




###
###  ARGPARSE
###
parser <- ArgumentParser()

parser$add_argument("-n", "--num_facs", type="character", dest="NUM_FACS", default="3",
                    help="num factors")

parser$add_argument("-i", "--tensor", type="character", dest="tensor_file", default="demo",
                help="pickled full path to input tensor")

parser$add_argument("-p", "--phe_contraint", type="character", dest="phe_contraint", default="ortnon",
                help="contraint on pheaxis: 'ortnon' or 'nonneg' ")

parser$add_argument("-t", "--time_contraint", type="character", dest="time_contraint", default="ortnon",
                help="contraint on timeaxis: 'ortnon' or 'nonneg' ")

parser$add_argument("-o", "--label", type="character", dest="output_dir", default="demo",
                    help="full path to output directory; new dir will be created! ")


args <- parser$parse_args()
NUM_FACS = as.integer(args$NUM_FACS)
OUTPUT_DIR = args$output_dir
tensor_file=args$tensor_file
phe_contraint=args$phe_contraint
time_contraint=args$time_contraint

if (!dir.exists(OUTPUT_DIR)){
    dir.create(OUTPUT_DIR)
} else {
    print("Dir already exists!")
}


# load tensor
source_python("helper_funcs_for_decomp.py")
pickle_data <- read_pickle(tensor_file)


logfile = file.path(OUTPUT_DIR, sprintf("%s_log.txt", Sys.Date()))
write("Running parafac using multiway package with inputs:",file=logfile,append=TRUE)
write(sprintf("INPUT FILE: %s", tensor_file),file=logfile,append=TRUE)
write(sprintf("# FACTORS : %s", NUM_FACS),file=logfile,append=TRUE)
write(sprintf("PHECODE CONTRAINT : %s", phe_contraint),file=logfile,append=TRUE)
write(sprintf("TIME CONTRAINT : %s", time_contraint),file=logfile,append=TRUE)


message(sprintf("# FACTORS %s. Loading from %s with dimensions: %s, %s, %s", NUM_FACS, basename(tensor_file), dim(pickle_data)[1], dim(pickle_data)[2], dim(pickle_data)[3]))
write(sprintf("Input tensor has dimensions: %s, %s, %s", dim(pickle_data)[1], dim(pickle_data)[2], dim(pickle_data)[3]), file=logfile,append=T)


###
### parafac
###

# set up parallel
cl <- makeCluster(4 )
ce <- clusterEvalQ(cl, library(multiway))
clusterSetRNGStream(cl, 1)
print(cl)


# parafac
tensor = pickle_data
nstart=20
ctol=1e-10
maxit=1000



start_time <- Sys.time()
write(sprintf("PARAFAC settings; nstart=%s, ctol=%s, maxit=%s", nstart,ctol,maxit), file=logfile,append=T)


pfacs <- parafac(tensor, nfac = NUM_FACS, nstart = nstart,
                        const = c(phe_contraint, time_contraint, "nonneg"),
                        ctol=ctol, maxit=maxit, parallel = TRUE, cl = cl, output='all' )


stopCluster(cl)
end_time <- Sys.time()
message("Done with  parafac.")
end_time - start_time



all_pfac = data.frame("SSE" = unlist(lapply(pfacs, function(x) x$SSE)), "Rsq" = unlist(lapply(pfacs, function(x) x$Rsq)),
               "niter" = unlist(lapply(pfacs, function(x) x$iter)), "converge" = unlist(lapply(pfacs, function(x) ifelse(x$cflag==0, TRUE,FALSE))),
                "ctol"=ctol, "maxiters"=maxit)


all_trials_pheortho_file=file.path(OUTPUT_DIR, sprintf('rank_%s_all_trial_pheortho.csv' ,NUM_FACS))
write.csv(all_pfac, all_trials_pheortho_file, row.names=F)
best_pfac = which(all_pfac$Rsq ==max(all_pfac$Rsq))


# BEST
pfac = pfacs[[best_pfac]]


# extract factors
phenoA = pfac$A
facB = pfac$B
facC = pfac$C
converted=pfac$cflag



# WRITE ortho parafac
ortho_pheo_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_phecode_factors_phe_ortho.csv' ,NUM_FACS))
ortho_time_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_time_since_delivery_factors_phe_ortho.csv' ,NUM_FACS))
ortho_individ_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_individ_factors_phe_ortho.csv' ,NUM_FACS))
write.csv(phenoA, ortho_pheo_output_file, row.names=F)
write.csv(facB, ortho_time_output_file, row.names=F)
write.csv(facC, ortho_individ_output_file, row.names=F)


# calc concordia metric
concordia_metric = corcondia(tensor, pfac)


line0=sprintf("%s,ortho,%s,%s,%s,%s,%s,%s", "NUM_FACS", "corcondia", "converge", "SSE", "Rsq","GCV", "n_iter")
line1=sprintf("%s,ortho,%s,%s,%s,%s,%s,%s", NUM_FACS, concordia_metric, ifelse(pfac$cflag ==0, TRUE, FALSE), pfac$SSE, pfac$Rsq,pfac$GCV, pfac$iter)


concord_file = file.path(OUTPUT_DIR, sprintf('rank_%s_corcondia_metrics.csv', NUM_FACS))
write(line0,file=concord_file,append=TRUE)
write(line1,file=concord_file,append=TRUE)

