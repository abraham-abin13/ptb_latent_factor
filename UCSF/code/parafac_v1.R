# Running tensor decomp using parafac from the multiway R package.
#
#
# Abin Abraham
# 2020-08-23



rm(list = ls())
library(multiway)
library(reticulate)
library(argparse)
library(haven) 
library(R.matlab)
library(parallel)
library(dplyr)


# ref:https://cran.r-project.org/web/packages/multiway/multiway.pdf
# ref: for 'const' parameters:  https://rdrr.io/cran/CMLS/src/R/const.R

TRAIN_DATA_ONLY=TRUE
DOWNSAMPLE_UCSF_TERM_TO_VAND_PTB_PERCENT = TRUE
NUM_FACS = 26
FILENAME = c("2025-02-27_1_tensor_all_term_preterm_within_5yr","2025-02-28_1_tensor_all_preterm_within_5yr",
             "2025-04-22_1_tensor_spontaneous_within_5yr", "2025-04-22_1_tensor_indicated_within_5yr")[1]
DIR = "O:/projects/ptb_diagnoses_latent-factor-analysis/"
dir.exists(paste(DIR,"tensors/",sep=""))
#list.files(paste(DIR,"tensors/",sep=""))
#OUTPUT_DIR = paste(DIR,"output/",FILENAME,sep="")
OUTPUT_DIR = paste(DIR,"output/", FILENAME,"_term-downsampled_20percent-ptb_90percent-train_10-test", sep="")
tensor_file = paste(DIR,"tensors/",FILENAME,".mat",sep="")
#tensor_file ==paste(DIR,"tensors/",FILENAME,"2025-02-24_1_tensor_all_term_preterm_within_5yr.mat" ,sep="")
#file.exists(tensor_file)
mat_file <- readMat(tensor_file)
tensor = mat_file$out
rm(mat_file)
pickle_data = tensor
rm(tensor)



phe_contraint="ortnon"
time_contraint="nonneg"
#setwd(getSrcDirectory(function(){})[1])

if (!dir.exists(OUTPUT_DIR)){
    dir.create(OUTPUT_DIR)
} 

# load tensor
#source_python("helper_funcs_for_decomp.py")
#pickle_data <- read_pickle(tensor_file)
#pickle_data = readRDS(file = tensor_file)
#pickle_data = read.table(tensor_file, header = TRUE)

if (DOWNSAMPLE_UCSF_TERM_TO_VAND_PTB_PERCENT){
  tensor_file_date = substr(FILENAME, 1, 12)
  cohort_name = substr(FILENAME, 20, nchar(FILENAME)-nchar("_within_5yr"))
  person_ids_axis_filename = paste(DIR,"tensors/",tensor_file_date,"_person_id_infs_axis", cohort_name,"_5years_postpreg_within_5yr.csv",sep="")
  person_ids_axis <- read.csv(person_ids_axis_filename, header=FALSE)
  cohort <- read.csv("O:/projects/ptb_diagnoses_latent-factor-analysis/data/2023-03-26_pdk_from_pdb_and_2025-09-25_pdb_extract.csv")
  cohort_in_tensor <- cohort[cohort$person_id_inf %in% person_ids_axis$V1, ]
  cohort_in_tensor <- cohort_in_tensor[!is.na(cohort_in_tensor$GAWEEKS), ]
  cohort_in_tensor <- cohort_in_tensor[!duplicated(cohort_in_tensor$person_id_inf), ]
  VAND_PRETERM_PERCENT = 0.2#9793/38402
  ucsf_preterm_precent = mean(cohort_in_tensor$GAWEEKS < 37,)# na.rm = TRUE)
  ucsf_n = nrow(cohort_in_tensor)
  ucsf_term_ids = cohort_in_tensor[cohort_in_tensor$GAWEEKS >= 37,]$person_id_inf
  ucsf_n_term = length(ucsf_term_ids)
  ucsf_n_preterm = as.integer(length(cohort_in_tensor[cohort_in_tensor$GAWEEKS < 37,]$person_id_inf))
  set.seed(123)
  term_ids_to_keep <- sample(
    unique(ucsf_term_ids),
    size = (ucsf_n_preterm/VAND_PRETERM_PERCENT)-ucsf_n_preterm
  )
  cohort_in_tensor_reduced_term <- cohort_in_tensor[cohort_in_tensor$person_id_inf %in% term_ids_to_keep, ]
  cohort_in_tensor_reduced_term_preterm <- rbind(cohort_in_tensor_reduced_term, 
                                                 cohort_in_tensor[cohort_in_tensor$GAWEEKS < 37,])
  
  ucsf_reduced_term_preterm_precent = mean(cohort_in_tensor_reduced_term_preterm$GAWEEKS < 37, na.rm = TRUE)
  pickle_data_downsampled_term <- pickle_data[, , person_ids_axis$V1 %in% cohort_in_tensor_reduced_term_preterm$person_id_inf]
  }
if (TRAIN_DATA_ONLY){
  cohort_in_tensor_reduced_term_preterm_ = cohort_in_tensor_reduced_term_preterm
  cohort_in_tensor_reduced_term_preterm_$preterm_bool <- cohort_in_tensor_reduced_term_preterm_$GAWEEKS < 37
  
  set.seed(123)
  train_df <- cohort_in_tensor_reduced_term_preterm_ %>%
    group_by(preterm_bool) %>%
    sample_frac(size = 0.9)
  table(train_df$preterm_bool)
  write.csv(train_df$person_id_inf, paste(DIR,"data/train90percent_downsampled-term_person_ids_inf.csv",sep=""), row.names=F, col.names=FALSE)
  test_df <- cohort_in_tensor_reduced_term_preterm_[
    !cohort_in_tensor_reduced_term_preterm_$person_id_inf %in% train_df$person_id_inf,
  ]
  table(test_df$preterm_bool)
  write.csv(test_df$person_id_inf, paste(DIR,"data/test10percent_downsampled-term_person_ids_inf.csv",sep=""), row.names=F, col.names=FALSE)
  pickle_data_90percent_train <- pickle_data[, , person_ids_axis$V1 %in% train_df$person_id_inf]
  pickle_data_10percent_test <- pickle_data[, , person_ids_axis$V1 %in% test_df$person_id_inf]
  pickle_data = pickle_data_90percent_train
  rm(pickle_data_90percent_train)
  #rm(pickle_data_downsampled_term)
  #rm(cohort)
  #rm(cohort_in_tensor)
  #rm(cohort_in_tensor_reduced)
  #rm(cohort_in_tensor_reduced_term)
  #rm(cohort_in_tensor_reduced_term_preterm)
  #rm(cohort_in_tensor_reduced_term_preterm_)
  #rm(train_indices)
  }

#for (NUM_FACS in 20:50) {#rev(40:50)) {
logfile = file.path(OUTPUT_DIR, sprintf("%s_log.txt", Sys.Date()))
write(sprintf("", tensor_file),file=logfile,append=TRUE)
write("\nRunning parafac using multiway package with inputs:",file=logfile,append=TRUE)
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
#tensor = pickle_data
#tensor = mat_file$out
nstart=20
ctol=1e-10
maxit=1000



start_time <- Sys.time()
write(sprintf("PARAFAC settings; nstart=%s, ctol=%s, maxit=%s", nstart,ctol,maxit), file=logfile,append=T)


pfacs <- parafac(pickle_data, nfac = NUM_FACS, nstart = nstart,
                        const = c(phe_contraint, time_contraint, "nonneg"),
                        ctol=ctol, maxit=maxit, parallel = TRUE, cl = cl, output='all' )


stopCluster(cl)
end_time <- Sys.time()
message("Done with  parafac.")
write(end_time - start_time, file=logfile,append=T)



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
if (TRAIN_DATA_ONLY){
  cl_test <- makeCluster(4 )
  ce_test <- clusterEvalQ(cl, library(multiway))
  clusterSetRNGStream(cl, 1)
  
  # apply the learned pattern to a new tensor
  pfacs_test <- parafac(
    pickle_data_10percent_test,
    nfac   = NUM_FACS,
    Afixed = phenoA,
    Bfixed = facB, 
    nstart = nstart,
    const = c(phe_contraint, time_contraint, "nonneg"),
    ctol=ctol, maxit=maxit, parallel = TRUE, cl = cl_test, output='all'
  )
  all_pfac_test = data.frame("SSE" = unlist(lapply(pfacs_test, function(x) x$SSE)), "Rsq" = unlist(lapply(pfacs_test, function(x) x$Rsq)),
                             "niter" = unlist(lapply(pfacs_test, function(x) x$iter)), "converge" = unlist(lapply(pfacs_test, function(x) ifelse(x$cflag==0, TRUE,FALSE))),
                             "ctol"=ctol, "maxiters"=maxit)
  
  
  best_pfac_test = which(all_pfac_test$Rsq ==max(all_pfac_test$Rsq))
  if (length(best_pfac_test) > 1) {best_pfac_test =best_pfac_test[1]}
  pfac_test = pfacs_test[[best_pfac_test]]
  facC_test <- pfac_test$C
  #X_new_hat <- fitted(fit_new)
  
  facC = rbind(facC, facC_test)
  stopCluster(cl_test)
}
converted=pfac$cflag



# WRITE ortho parafac
ortho_pheo_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_phecode_factors_phe_ortho.csv' ,NUM_FACS))
ortho_time_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_time_since_delivery_factors_phe_ortho.csv' ,NUM_FACS))
ortho_individ_output_file=file.path(OUTPUT_DIR, sprintf('rank_%s_individ_factors_phe_ortho.csv' ,NUM_FACS))
write.csv(phenoA, ortho_pheo_output_file, row.names=F)
write.csv(facB, ortho_time_output_file, row.names=F)
write.csv(facC, ortho_individ_output_file, row.names=F)


# calc concordia metric
concordia_metric = corcondia(pickle_data, pfac)


line0=sprintf("%s,%s,%s,%s,%s,%s,%s", "NUM_FACS", "corcondia", "converge", "SSE", "Rsq","GCV", "n_iter")
line1=sprintf("%s,%s,%s,%s,%s,%s,%s", NUM_FACS, concordia_metric, ifelse(pfac$cflag ==0, TRUE, FALSE), pfac$SSE, pfac$Rsq,pfac$GCV, pfac$iter)


concord_file = file.path(OUTPUT_DIR, sprintf('rank_%s_corcondia_metrics.csv', NUM_FACS))
write(line0,file=concord_file,append=TRUE)
write(line1,file=concord_file,append=TRUE)


