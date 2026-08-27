rm(list = ls())
library(multiway)
library(reticulate)
library(argparse)
library(haven) 
library(R.matlab)
library(parallel)


# ref:https://cran.r-project.org/web/packages/multiway/multiway.pdf
# ref: for 'const' parameters:  https://rdrr.io/cran/CMLS/src/R/const.R

TRAIN_DATA_ONLY=TRUE
DOWNSAMPLE_UCSF_TERM_TO_VAND_PTB_PERCENT = TRUE
NUM_FACS = 5
FILENAME = c("2025-02-27_1_tensor_all_term_preterm_within_5yr","2025-02-28_1_tensor_all_preterm_within_5yr",
             "2025-04-22_1_tensor_spontaneous_within_5yr", "2025-04-22_1_tensor_indicated_within_5yr")[1]
DIR = "O:/projects/ptb_diagnoses_latent-factor-analysis/"
dir.exists(paste(DIR,"tensors/",sep=""))
#list.files(paste(DIR,"tensors/",sep=""))
#OUTPUT_DIR = paste(DIR,"output/",FILENAME,sep="")
OUTPUT_DIR = paste(DIR,"output/", FILENAME,"_term-downsampled_90percent-train", sep="")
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
  VAND_PRETERM_PERCENT = 9793/38402
  ucsf_preterm_precent = mean(cohort_in_tensor$GAWEEKS < 37, na.rm = TRUE)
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
  
  # I think there are some duplicate IDs but when dropped the percent should equal Vanderbilt
  ucsf_reduced_term_preterm_precent = mean(cohort_in_tensor_reduced_term_preterm$GAWEEKS < 37, na.rm = TRUE)
  pickle_data_downsampled_term <- pickle_data[, , person_ids_axis$V1 %in% cohort_in_tensor_reduced_term_preterm$person_id_inf]
}
if (TRAIN_DATA_ONLY){
  cohort_in_tensor_reduced_term_preterm_ = cohort_in_tensor_reduced_term_preterm
  cohort_in_tensor_reduced_term_preterm_$preterm_bool <- cohort_in_tensor_reduced_term_preterm_$GAWEEKS < 37
  
  set.seed(123)
  
  train_indices <- unlist(
    by(
      seq_len(nrow(cohort_in_tensor_reduced_term_preterm_)),
      cohort_in_tensor_reduced_term_preterm_$preterm_bool,
      function(idx) sample(idx, size = floor(0.9 * length(idx)))
    )
  )
  
  train_df <- cohort_in_tensor_reduced_term_preterm_[train_indices, ]
  test_df <- cohort_in_tensor_reduced_term_preterm_[-train_indices, ]
  pickle_data_90percent_train <- pickle_data[, , person_ids_axis$V1 %in% train_df$person_id_inf]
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