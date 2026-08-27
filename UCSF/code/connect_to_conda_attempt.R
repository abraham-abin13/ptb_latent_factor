library(reticulate)
getwd()
FILENAME = c("2025-02-24_1_tensor_all_term_preterm_within_5yr","2025-02-25_1_tensor_all_preterm_within_5yr")[2]
DIR = "N:/projects/ptb_diagnoses_latent-factor-analysis/latent_factor_analysis/"
dir.exists(paste(DIR,"tensors/",sep=""))
list.files(paste(DIR,"tensors/",sep=""))
tensor_file = paste(DIR,"tensors/",FILENAME,".pickle",sep="")
#untrace(readRDS, quote(print(ls.str())))

py_install("pandas")
pd <- import("pandas")
pickle_data <- pd$read_pickle(tensor_file)

virtualenv_install("r-reticulate", "pickle")
pd <- import("pandas")
pickle_data <- pd$read_pickle(tensor_file)

dir.exists("N:/projects/ptb_diagnoses_latent-factor-analysis/latent_factor_analysis/tensors/")
list.files("C:/Users/htakasuka")
list.files("C:/Users/htakasuka/.conda")
#list.files("\\\\ars-data-01/AllUsers_MyDocs/Users/htakasuka")

Sys.setenv(RETICULATE_PYTHON = "C:/Users/htakasuka/.conda/envs/py38_ml")
use_python("C:/tools/Anaconda3/")
use_python("C:/Users/htakasuka/.conda/envs/py38_ml/python.exe")

use_condaenv('py38_ml', )
use_condaenv(condaenv='py38_ml', conda="C:/Users/htakasuka/.conda/envs/py38_ml/python.exe")
#conda="C:/tools/miniconda")#conda="C:/Users/htakasuka/.conda/envs/py38_ml") #C:\tools\Anaconda3\python.exe
#use_condaenv(condaenv='py38_ml', conda="/dors/capra_lab/users/abraha1/conda/envs/py38_ml")