# this is the pipeline for the PTB phecodes project

library(DBI)
library(odbc)
library(glue)
library(lubridate)
library(dplyr)
library(tidyr)

# GLOBALS AND PRESETS ####
from_scratch <<- 0  # indicates whether to run the whole program from scratch

file_select = function(myfile) {
  # this function picks the most recent file by datestring in the filename
  files = list.files(data_dir, pattern = paste0("[0-9]{4}-[0-9]{2}-[0-9]{2}_", myfile))
  maxdate = max(do.call(c, lapply(files, function(x) ymd(gsub("[a-zA-Z._]", "", x)))))
  
  return(paste0(maxdate, '_', myfile, '.csv'))
}

rerun = function(myfile) {
  if (from_scratch == 1 | !file.exists(myfile)) {
    return(1)
  } else {
    return(0)
  }
  
}


## directories ####
base_dir <<- 'Z:\\Birth_IRB1722929/projects/ptb_diagnoses/'
defs_dir <<- paste0(base_dir, 'defs/')
data_dir<<- paste0(base_dir, 'data/')
intermediate_dir <<- paste0(base_dir, 'intermediate/')
image_dir <<- paste0(base_dir, 'images/')
output_dir <<- paste0(base_dir, 'output/')

image_name = function(img_name) {return(paste0(image_dir, img_name, '.png'))}
csv_write = function(df, dfname) {
  write.csv(df, file = paste0(intermediate_dir, dfname, '_', Sys.Date(), '.csv'), row.names = F)
}

# READ IN COHORT ####
cohort = read.csv(paste0(data_dir, file_select('cohort_cdw')))
cohort$delivery_date = as.Date(cohort$BirthInstant)

cohort$preg_start = ymd(cohort$delivery_date) - days(cohort$GestationalAgeDays)

con <- dbConnect(odbc::odbc(),
                 Driver = "ODBC Driver 17 for SQL Server",
                 #Database = "omop_deid",
                 Server = "QcDidDwDb001.ucsfmedicalcenter.org",
                 Trusted_Connection = "yes",
                 #Port = 1433
)

patientkeys = unique(list(cohort$MotherPatientKey)[[1]])
patientkeys = patientkeys[!sapply(patientkeys, is.na)]

# identify date offset in omop
sqlstring =  glue::glue_sql(
  "SELECT PatientKey, DurableKey, PatientEpicId, PrimaryMrn, BirthDate, Ethnicity, FirstRace
    FROM CDW_NEW.deid.PatientDim
    WHERE PatientKey IN ({patientkeys*})", .con = con)
person_cdw = dbGetQuery(con, sqlstring)

# check that birthdates are the same between cdw and omop
durablekeys = unique(list(person_cdw$DurableKey)[[1]])
durablekeys = durablekeys[!sapply(durablekeys, is.na)]

sqlstring =  glue::glue_sql(
  "SELECT person_id, person_source_value, birth_datetime
    FROM OMOP_DEID.omop.person
    WHERE person_source_value IN ({durablekeys*})", .con = con)
person_omop = dbGetQuery(con, sqlstring)

person_omop$birth_omop = as.Date(person_omop$birth_datetime)

person_verify = merge(person_cdw, person_omop, by.x = 'DurableKey', by.y = 'person_source_value')
person_verify = person_verify %>% mutate(same_date = case_when(birth_omop == BirthDate ~ TRUE, TRUE ~ FALSE))
nrow(person_verify[!person_verify$same_date,]) == 0  # check for true

cohort = merge(cohort, person_verify, by.x = 'MotherPatientKey', by.y = 'PatientKey')

# calculate maternal age at pregnancy start
cohort$MATAGE = interval(cohort$BirthDate, cohort$preg_start)/years(1)

# drop unknown birthdates
cohort = cohort %>% filter(!is.na(delivery_date))

# calculate gestational weeks
cohort$GAWEEKS = floor(cohort$GestationalAgeDays/7)

# write intermediate cohort file
csv_write(cohort, 'cohort_firsts')

# get conditions, write
mindate = ymd('2012-01-01')
maxdate = max(ymd(cohort$preg_start))

pids = unique(list(cohort$person_id)[[1]])
pids = pids[!sapply(pids, is.na)]

sqlstring =  glue::glue_sql("SELECT CO.person_id, CO.condition_occurrence_id, CO.condition_concept_id, CO.condition_start_date, CO.condition_end_date, 
      CO.condition_type_concept_id, CO.condition_source_value
    FROM omop_deid.omop.condition_occurrence CO
    WHERE CO.person_id in ({pids*})", .con = con)
conditions = dbGetQuery(con, sqlstring)

csv_write(conditions, 'conditions_raw')

# merge conditions and filter by date.
person_cond = merge(cohort, conditions, by = 'person_id')

person_cond_filter = person_cond[person_cond$condition_start_date < person_cond$preg_start, ]
cond_unique = person_cond_filter %>%  # consider conditions as binary, rather than count data
  select(person_id, condition_concept_id, condition_source_value) %>%
  distinct()


########################################
# CREATE CONDITIONS TO PHECODES MAP ####
########################################

phe_defs = read.csv(paste0(defs_dir, 'phecode_definitions1.2.csv'))
icd9_to_phecode = read.csv(paste0(defs_dir, 'phecode_icd9_rolled.csv'))
icd10_to_phecode = read.csv(paste0(defs_dir, 'Phecode_map_v1_2_icd10cm_beta.csv'))

conditions_to_map = conditions %>% dplyr::select(condition_concept_id, condition_source_value) %>%
  distinct()


phecodes10 = merge(conditions_to_map, icd10_to_phecode, 
                   by.x = 'condition_source_value', by.y = 'icd10cm', all.x = T)
phecodes9 = merge(conditions_to_map, icd9_to_phecode,
                  by.x = 'condition_source_value', by.y = 'ICD9', all.x = T)

icd10map = icd10_to_phecode %>% select(icd10cm, phecode) %>% 
  mutate(icd_type = 'icd10') %>% rename(ICD = icd10cm)
icd9map = icd9_to_phecode %>% select(ICD9, PheCode) %>%
  mutate(icd_type = 'icd9') %>% rename(ICD = ICD9, phecode = PheCode)

phecode_map = rbind(icd10map, icd9map)

mapped = merge(conditions_to_map, phecode_map, by.x = "condition_source_value", by.y = "ICD")
mapped = merge(mapped, phe_defs, by = 'phecode')

#################################
# MAP CONDITIONS TO PHECODES ####
#################################

conds = merge(cond_unique, mapped, by = 'condition_source_value')
conds$phecode_int = floor(conds$phecode)
conds$phestring = paste0('P', conds$phecode)


conds_binary = conds %>% 
  select(person_id, phestring) %>% 
  distinct() %>% mutate(presence = 1) %>%
  pivot_wider(names_from = phestring, values_from = presence, values_fill = 0)

#################################
# WRITE FILES TO BE ANALYZED ####
#################################
csv_write(conds_binary, 'conditions_binary')
csv_write(df,'births')










