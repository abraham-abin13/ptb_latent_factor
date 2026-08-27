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

conditions_to_home_db <- function(df){
  
  con <- dbConnect(odbc::odbc(), 
                    .connection_string = 
                      'driver={SQL Server};server=QCDIDDWDB001.ucsfmedicalcenter.org;trusted_connection=true')
  
  pids = unique(list(df$person_id_mom)[[1]])
  
  dbRemoveTable(con_home_dir, 'ptbd_condition_occurrence', fail_if_missing = F)
  sqlstring = glue_sql(
    "SELECT CO.person_id, CO.condition_occurrence_id, CO.condition_concept_id, CO.condition_start_date, CO.condition_end_date, 
      CO.condition_type_concept_id, CO.condition_source_value
    INTO home_jcostello.dbo.ptbd_condition_occurrence
    FROM omop_deid.omop.condition_occurrence CO
    WHERE CO.person_id in ({pids*})", .con = con)
  dbExecute(con, sqlstring)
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
cohort_full = read.csv(paste0(data_dir, file_select('pdk_from_pdb')))


df = cohort_full
df <- df %>% select(-c('PDK_inf', "X", 'LIVEBIRTH')) %>%
  filter(!is.na(PDK_mom) & !is.na(person_id_mom) & !is.na(GAWEEKS) & SINGLETON == "1: Yes") %>% distinct()

df_first = df %>% select('person_id_mom', 'DELDATE') %>%
  group_by(person_id_mom) %>%
  summarise(DELDATE = min(DELDATE))

df = merge(df_first, df, by =c('person_id_mom', 'DELDATE'))

#  remove records with multiple accounts for the same delivery
#   these are all singleton deliveries
non_duplicated = df %>% group_by(PDK_mom, DELDATE) %>% 
  summarize(countid=n()) %>% filter(countid == 1) %>% select(-countid)

df <- merge(df, non_duplicated, by = c('PDK_mom', 'DELDATE'))

# only consider diagnoses before conception
df$preg_start = ymd(df$DELDATE) - weeks(df$GAWEEKS)


con_home_dir <<- dbConnect(odbc::odbc(), 
                                  .connection_string = 'driver={SQL Server};server=QCDIDDWDB001.ucsfmedicalcenter.org;Database=home_jcostello;trusted_connection=true')
dbWriteTable(con_home_dir, "ptbd_first_pregnancy", df, overwrite= T)


#####################
# GET CONDITIONS ####
#####################


if (from_scratch) {  # this requires a large database query - run only if necessary
  conditions_to_home_db(df)
}

conditions = dbGetQuery(con_home_dir, 'SELECT * FROM home_jcostello.dbo.ptbd_condition_occurrence')

conditions = merge(conditions, df, by.x = 'person_id', by.y = 'person_id_mom')
conditions = conditions[conditions$condition_start_date < conditions$preg_start, ]
cond_unique = conditions %>%  # consider conditions as binary, rather than count data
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

conds = merge(cond_unique, df, by.x = 'person_id', by.y = 'person_id_mom')
conds = merge(conds, mapped, by = 'condition_source_value')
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

